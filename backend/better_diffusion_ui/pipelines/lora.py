"""LoRA adapters: loaded through peft, then folded into the weight of each layer they target.

Strengths are updated in place. The layer adds the deltas to its weight on every forward and keeps one GEMM,
instead of peft's two rank-r GEMMs per adapter over the activations, whose extra leaf modules each get a
group-offload hook and break the compiled graph. A fused adapter is added into the weight once at load instead.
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

from . import loading, quant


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

    @property
    def bias(self) -> torch.Tensor | None:
        b = self._parameters.get("bias")  # QuantLinear keeps a None bias as a plain attribute instead
        for k, (_, _, scale) in enumerate(self.lora_adapters):
            if (delta := getattr(self, f"lora_bias{k}", None)) is not None:
                b = b + delta * scale
        return b

    def lora_activations(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        for down, up, scale in self._lora():
            y = y + F.linear(F.linear(x, down), up) * scale
        return y


_LORA_CLASSES = {
    cls: type(f"Lora{cls.__name__}", (_Lora, cls), {}) for cls in (torch.nn.Linear, torch.nn.Conv2d, quant.QuantLinear)
}


def unwrap_peft(
    pipe: Any,
    fused: list[float | None] | None = None,
    device: str = "cpu",
    biases: list[dict[str, torch.Tensor]] | None = None,
) -> None:
    """Swap each peft LoRA wrapper for its base layer, which then carries the LoRA weights itself.

    An adapter whose `fused` strength is set is added into the base weight once on `device`, so it costs nothing
    per forward; QuantLinear's storage stays quantized, so there it keeps its buffers at that fixed strength.
    `biases[i]` holds adapter i's bias deltas keyed "component.module", each on a layer that adapter also targets.
    """
    loading.check_cancelled()
    for component, mod in pipe.components.items():
        if not isinstance(mod, torch.nn.Module):
            continue
        for name, layer in [(n, m) for n, m in mod.named_modules() if isinstance(m, LoraLayer)]:
            loading.check_cancelled()
            base = layer.get_base_layer()
            if type(base) not in _LORA_CLASSES:
                raise ValueError(f"LoRA on {type(base).__name__} layers ({name}) is not supported")
            is_quant = isinstance(base, quant.QuantLinear)
            dtype = base.dtype if is_quant else base.weight.dtype
            adapters: list[tuple[int, float, torch.Tensor]] = []
            deltas: list[tuple[torch.Tensor, torch.Tensor, float]] = []
            for adapter in layer.lora_A:
                down, up = layer.lora_A[adapter].weight.detach(), layer.lora_B[adapter]
                if up.bias is not None:
                    raise ValueError(f"LoRA with bias ({name}) is not supported")
                up = up.weight.detach()
                index = int(adapter.removeprefix("lora"))
                scale = float(layer.scaling[adapter])
                strength = fused[index] if fused else None
                bias = biases[index].pop(f"{component}.{name}", None) if biases else None
                if bias is not None and base.bias is None:
                    raise ValueError(f"LoRA bias on {name}, which has no bias")
                if strength is not None and not is_quant:
                    deltas.append((up, down, scale * strength))
                    if bias is not None:
                        with torch.no_grad():
                            base.bias.add_(bias.to(base.bias), alpha=scale * strength)
                    continue
                k = len(adapters)
                base.register_buffer(f"lora_down{k}", down.flatten(1).to(dtype))
                base.register_buffer(f"lora_up{k}", up.flatten(1).to(dtype))
                if bias is not None:
                    base.register_buffer(f"lora_bias{k}", bias.to(base.bias))
                adapters.append((index, scale, torch.tensor(scale * (1.0 if strength is None else strength))))
            if deltas:  # one upload and download per layer; fp32 GEMMs on the CPU take 20 s for MOSS-Image
                w = base.weight
                with torch.no_grad():
                    acc = w.flatten(1).to(device).float()
                    for up, down, alpha in deltas:
                        loading.check_cancelled()
                        acc.addmm_(up.flatten(1).to(device).float(), down.flatten(1).to(device).float(), alpha=alpha)
                    w.copy_(acc.to(w.dtype).view(w.shape))
            if adapters:
                base.lora_adapters = adapters
                base.__class__ = _LORA_CLASSES[type(base)]
            parent, _, attr = name.rpartition(".")
            setattr(mod.get_submodule(parent), attr, base)
    for left in biases or ():
        if left:
            raise ValueError(f"LoRA bias on {next(iter(left))} has no LoRA weights on the same layer")


def _lora_layers(pipe: Any) -> list[LoraLayer]:
    return [
        layer
        for mod in pipe.components.values()
        if isinstance(mod, torch.nn.Module)
        for layer in mod.modules()
        if isinstance(layer, LoraLayer)
    ]


def fold_alpha(sd: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Group LoRA tensors (lora_down/up or lora_A/B) into {module: (down, up)} with alpha / rank folded into up."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in sd.items():
        key = loading.strip_any_prefix(key, prefixes)
        for suffix, part in (
            (".lora_down.weight", "A"),
            (".lora_A.weight", "A"),
            (".lora_up.weight", "B"),
            (".lora_B.weight", "B"),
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
    loras: list[tuple[Path, float | None]],
    device: str,
    adapt: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
) -> None:
    """Inject one adapter per (file, fused strength or None to set it later), all active.

    Call before offload hooks and torch.compile. Pipelines without diffusers' load_lora_weights need `adapt`
    to produce peft keys for pipe.transformer. `adapt` may also return "component.module.diff_b" bias deltas.
    """
    if not loras:
        return
    loading.report_phase("applying_loras")
    transformers_logging.disable_progress_bar()  # text encoder adapters print a "Loading weights" bar each
    biases: list[dict[str, torch.Tensor]] = []
    for i, (path, _) in enumerate(loras):
        loading.check_cancelled()
        name = adapter_name(i)
        with loading.hashing(path):
            sd = load_file(path)
        if any("dora_scale" in k for k in sd):  # diffusers drops it with only a warning
            raise ValueError(f"LoRA {path.name} is a DoRA, which is not supported")
        if adapt:
            sd = adapt(sd)
        biases.append(
            {k.removesuffix(".diff_b"): sd.pop(k) for k in [k for k in sd if k.endswith(".diff_b")]} if adapt else {}
        )
        if hasattr(pipe, "load_lora_weights"):
            pipe.load_lora_weights(sd, adapter_name=name)
        else:
            pipe.transformer.load_lora_adapter(sd, prefix=None, adapter_name=name)
        if not any(name in layer.lora_A for layer in _lora_layers(pipe)):
            raise ValueError(f"LoRA {path.name} matches no layers of this model")
    unwrap_peft(pipe, [strength for _, strength in loras], device, biases)


def set_weights(pipe: Any, weights: list[float]) -> None:
    """Scale each adapter in place; tensor scalings keep torch.compile from recompiling per strength."""
    for mod in pipe.components.values():
        if isinstance(mod, torch.nn.Module):
            for layer in mod.modules():
                if isinstance(layer, _Lora):
                    for index, alpha_over_r, scale in layer.lora_adapters:
                        scale.fill_(weights[index] * alpha_over_r)


def weights_key(*modules: Any) -> tuple[float, ...]:
    """Current unfused LoRA scales on `modules`; empty when no LoRA targets them."""
    scales: dict[int, float] = {}
    for mod in modules:
        if isinstance(mod, torch.nn.Module):
            for layer in mod.modules():
                if isinstance(layer, _Lora):
                    for index, _, scale in layer.lora_adapters:
                        scales[index] = float(scale)
    return tuple(v for _, v in sorted(scales.items()))
