"""LoRA adapters: loaded through peft, then folded into the weight of each layer they target.

Strengths are updated in place. The layer adds the deltas to its weight on every forward and keeps one GEMM,
instead of peft's two rank-r GEMMs per adapter over the activations, whose extra leaf modules each get a
group-offload hook and break the compiled graph.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file
from transformers.utils import logging as transformers_logging

from . import common, quant


def adapter_name(index: int) -> str:
    return f"lora{index}"


class _Lora:
    """Mixin for a layer with LoRA deltas in buffers lora_down{k} [r, in * kernel] / lora_up{k} [out, r]."""

    # (adapter index, alpha / r, CPU scalar strength * alpha / r): scalars mix with GPU tensors without a copy
    lora_adapters: list[tuple[int, float, torch.Tensor]]

    def _lora(self) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return [
            (getattr(self, f"lora_down{k}"), getattr(self, f"lora_up{k}"), scale)
            for k, (_, _, scale) in enumerate(self.lora_adapters)
        ]

    @property
    def weight(self) -> torch.Tensor:
        w = super().weight if isinstance(self, quant.QuantLinear) else self._parameters["weight"]
        shape = w.shape
        w = w.flatten(1)
        for down, up, scale in self._lora():
            w = torch.addmm(w, up * scale, down)  # the add rides in the GEMM epilogue, not a weight-sized pass
        return w.view(shape)

    def lora_activations(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        for down, up, scale in self._lora():
            y = y + F.linear(F.linear(x, down), up) * scale
        return y


_LORA_CLASSES = {
    cls: type(f"Lora{cls.__name__}", (_Lora, cls), {})
    for cls in (torch.nn.Linear, torch.nn.Conv2d, quant.QuantLinear)
}


def unwrap_peft(pipe: Any) -> None:
    """Swap each peft LoRA wrapper for its base layer, which then carries the LoRA weights itself."""
    for mod in pipe.components.values():
        if not isinstance(mod, torch.nn.Module):
            continue
        for name, layer in [(n, m) for n, m in mod.named_modules() if isinstance(m, LoraLayer)]:
            base = layer.get_base_layer()
            if type(base) not in _LORA_CLASSES:
                raise ValueError(f"LoRA on {type(base).__name__} layers ({name}) is not supported")
            dtype = base.dtype if isinstance(base, quant.QuantLinear) else base.weight.dtype
            base.lora_adapters = []
            for k, adapter in enumerate(layer.lora_A):
                down, up = layer.lora_A[adapter], layer.lora_B[adapter]
                if up.bias is not None:
                    raise ValueError(f"LoRA with bias ({name}) is not supported")
                base.register_buffer(f"lora_down{k}", down.weight.detach().flatten(1).to(dtype))
                base.register_buffer(f"lora_up{k}", up.weight.detach().flatten(1).to(dtype))
                scale = float(layer.scaling[adapter])
                base.lora_adapters.append((int(adapter.removeprefix("lora")), scale, torch.tensor(scale)))
            base.__class__ = _LORA_CLASSES[type(base)]
            parent, _, attr = name.rpartition(".")
            setattr(mod.get_submodule(parent), attr, base)


def _lora_layers(pipe: Any) -> list[LoraLayer]:
    return [
        layer
        for mod in pipe.components.values()
        if isinstance(mod, torch.nn.Module)
        for layer in mod.modules()
        if isinstance(layer, LoraLayer)
    ]


def fold_alpha(
    sd: dict[str, torch.Tensor], prefixes: tuple[str, ...]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group Kohya / ComfyUI LoRA tensors into {module: (down, up)} with alpha / rank folded into up."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in sd.items():
        key = common.strip_any_prefix(key, prefixes)
        for suffix, part in (
            (".lora_down.weight", "A"), (".lora_A.weight", "A"),
            (".lora_up.weight", "B"), (".lora_B.weight", "B"),
            (".alpha", "alpha"),
        ):
            if key.endswith(suffix):
                pairs.setdefault(key.removesuffix(suffix), {})[part] = tensor
                break
        else:
            raise ValueError(f"Unsupported LoRA key: {key}")
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for base, t in pairs.items():
        if "A" not in t or "B" not in t:
            continue
        down, up = t["A"], t["B"]
        if "alpha" in t:  # peft's default lora_alpha equals the rank, so fold alpha / rank into B
            up = up * (t["alpha"].item() / down.shape[0])
        out[base] = (down, up)
    return out


def kohya_resolver(module_paths: Iterable[str]) -> Callable[[str], str]:
    """Map Kohya's `lora_unet_` + "_"-joined module paths back to the original dotted checkpoint paths."""
    table = {path.replace(".", "_"): path for path in module_paths}

    def resolve(base: str) -> str:
        if not base.startswith("lora_unet_"):
            return base
        if (path := table.get(base.removeprefix("lora_unet_"))) is None:
            raise ValueError(f"LoRA module {base} does not exist in this model")
        return path

    return resolve


def load(
    pipe: Any,
    paths: list[Path],
    adapt: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
) -> None:
    """Inject one adapter per file, all active; call before offload hooks and torch.compile.

    Pipelines without diffusers' load_lora_weights need `adapt` to produce peft keys for pipe.transformer.
    """
    if not paths:
        return
    transformers_logging.disable_progress_bar()  # text encoder adapters print a "Loading weights" bar each
    for i, path in enumerate(paths):
        name = adapter_name(i)
        sd = load_file(path)
        if any("dora_scale" in k for k in sd):  # diffusers drops it with only a warning
            raise ValueError(f"LoRA {path.name} is a DoRA, which is not supported")
        if adapt:
            sd = adapt(sd)
        if hasattr(pipe, "load_lora_weights"):
            pipe.load_lora_weights(sd, adapter_name=name)
        else:
            pipe.transformer.load_lora_adapter(sd, prefix=None, adapter_name=name)
        if not any(name in layer.lora_A for layer in _lora_layers(pipe)):
            raise ValueError(f"LoRA {path.name} matches no layers of this model")
    unwrap_peft(pipe)


def set_weights(pipe: Any, weights: list[float]) -> None:
    """Scale each adapter in place; tensor scalings keep torch.compile from recompiling per strength."""
    for mod in pipe.components.values():
        if isinstance(mod, torch.nn.Module):
            for layer in mod.modules():
                if isinstance(layer, _Lora):
                    for index, alpha_over_r, scale in layer.lora_adapters:
                        scale.fill_(weights[index] * alpha_over_r)
