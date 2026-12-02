"""LoRA adapters via peft: injected before offload / torch.compile, strengths updated in place."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file
from transformers.utils import logging as transformers_logging

from . import common


def adapter_name(index: int) -> str:
    return f"lora{index}"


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
    for layer in _lora_layers(pipe):
        layer.set_adapter(list(layer.lora_A.keys()))


def set_weights(pipe: Any, weights: list[float]) -> None:
    """Scale each adapter in place; tensor scalings keep torch.compile from recompiling per strength."""
    for layer in _lora_layers(pipe):
        for name in layer.lora_A:
            value = weights[int(name.removeprefix("lora"))] * layer.lora_alpha[name] / layer.r[name]
            current = layer.scaling[name]
            if isinstance(current, torch.Tensor):
                current.fill_(value)
            else:
                layer.scaling[name] = torch.tensor(value)
