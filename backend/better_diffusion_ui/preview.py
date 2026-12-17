"""Live previews: decode each step's latents with a tiny autoencoder (TAESD family).

Decoder layouts are trimmed from madebyollin/taesd (taesd.py) and madebyollin/taehv (taehv.py),
both MIT licensed, (c) Ollin Boer Bohan; see THIRD_PARTY_NOTICES.md.
"""

import base64
import io
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn

from . import models

log = logging.getLogger(__name__)

MAX_SIDE = 512  # preview pixels; also caps the decode cost at large resolutions


def _conv(n_in: int, n_out: int, **kw) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _Block(nn.Module):
    def __init__(self, n: int, use_midblock_gn: bool = False):
        super().__init__()
        self.conv = nn.Sequential(_conv(n, n), nn.ReLU(), _conv(n, n), nn.ReLU(), _conv(n, n))
        self.skip = nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            self.pool = nn.Sequential(
                nn.Conv2d(n, n * 4, 1, bias=False),
                nn.GroupNorm(4, n * 4),
                nn.ReLU(),
                nn.Conv2d(n * 4, n, 1, bias=False),
            )

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def _taesd_decoder(latent_channels: int, use_midblock_gn: bool = False) -> nn.Sequential:
    def mid():
        return [_Block(64, use_midblock_gn) for _ in range(3)]

    def up():
        return [nn.Upsample(scale_factor=2), _conv(64, 64, bias=False)]

    return nn.Sequential(
        _Clamp(), _conv(latent_channels, 64), nn.ReLU(),
        *mid(), *up(), *[_Block(64) for _ in range(3)], *up(), *[_Block(64) for _ in range(3)], *up(),
        _Block(64), _conv(64, 3),
    )  # fmt: skip


class _MemBlock(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.conv = nn.Sequential(_conv(n * 2, n), nn.ReLU(), _conv(n, n), nn.ReLU(), _conv(n, n))
        self.skip = nn.Identity()
        self.act = nn.ReLU()

    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))


class _TGrow(nn.Module):
    def __init__(self, n: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n, n * stride, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


def _taew_decoder(latent_channels: int = 16, patch: int = 1) -> nn.Sequential:
    """TAEHV decoder, time upscale (1, 2, 2): taew2_1 (Wan 2.1 latent space, 16 channels) or taeh3 (MiniMax H3,
    24 channels, 2x2 output patches)."""
    layers: list[nn.Module] = [_Clamp(), _conv(latent_channels, 256), nn.ReLU()]
    for n_in, n_out, t in ((256, 128, 1), (128, 64, 2), (64, 64, 2)):
        layers += [_MemBlock(n_in), _MemBlock(n_in), _MemBlock(n_in)]
        layers += [nn.Upsample(scale_factor=2), _TGrow(n_in, t), _conv(n_in, n_out, bias=False)]
    layers += [nn.ReLU(), _conv(64, 3 * patch**2)]
    return nn.Sequential(*layers, *([nn.PixelShuffle(patch)] if patch > 1 else []))


def _decode_taew(model: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """One latent frame -> the last of the frames TGrow expands it into (taehv trims the earlier ones)."""
    n = x.shape[0]
    for b in model:
        if isinstance(b, _MemBlock):
            frames = x.reshape(n, -1, *x.shape[1:])
            past = F.pad(frames, (0, 0, 0, 0, 0, 0, 1, 0))[:, : frames.shape[1]].reshape(x.shape)
            x = b(x, past)
        else:
            x = b(x)
    return x.reshape(n, -1, *x.shape[1:])[:, -1]


def _unpatchify(x: torch.Tensor) -> torch.Tensor:
    """MOSS / FLUX.2 [B, 128, h, w] -> [B, 32, 2h, 2w], same as the pipeline does before vae.decode."""
    b, c, h, w = x.shape
    return x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)


def _diffusers_tiny_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    # diffusers' DecoderTiny applies the clamp in forward(), so its layer indices are one lower
    out = {}
    for k, v in sd.items():
        if k.startswith("decoder.layers."):
            idx, rest = k.removeprefix("decoder.layers.").split(".", 1)
            out[f"{int(idx) + 1}.{rest}"] = v
    return out


def _taew_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("decoder."): v for k, v in sd.items() if k.startswith("decoder.")}


@dataclass(frozen=True)
class _Spec:
    repo: str
    filename: str
    revision: str
    build: Callable[[], nn.Sequential]
    keys: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]  # checkpoint -> our layer names
    prepare: Callable[[torch.Tensor], torch.Tensor]  # pipeline latents -> [B, C, H, W] decoder input
    decode: Callable[[nn.Sequential, torch.Tensor], torch.Tensor] = lambda model, x: model(x)
    upscale: int = 8  # pixels per decoder input pixel


_SDXL = _Spec(
    "madebyollin/taesdxl", "taesdxl_decoder.safetensors", "b20258aaef75ef61e659c1e0f14f251cf0ad153e",
    lambda: _taesd_decoder(4), lambda sd: sd, lambda x: x,
)  # fmt: skip
# unmodified mirror of madebyollin/taehv safetensors/taew2_1.safetensors (sha256 04766eac…a93f)
_QWEN_IMAGE_VAE = _Spec(
    "OzzyGT/taew2_1", "taew2_1.safetensors", "4f23bfa06fbb9bc3331d70db8c1dfc5eb2cd1441",
    _taew_decoder, _taew_keys, lambda x: x[:, :, -1], _decode_taew,
)  # fmt: skip
SPECS: dict[str, _Spec] = {
    "sdxl": _SDXL,
    "sdxl_split": _SDXL,
    "anima": _QWEN_IMAGE_VAE,
    "anima_3_8b": _QWEN_IMAGE_VAE,
    "krea2": _QWEN_IMAGE_VAE,  # the runner unpacks its latents to [B, C, T, H, W]
    "krea2_turbo": _QWEN_IMAGE_VAE,
    "moss_image": _Spec(
        "madebyollin/taef2", "taef2.safetensors", "bd244ebfe4398c84fbf312a2f1c868c676b500e3",
        lambda: _taesd_decoder(32, use_midblock_gn=True), _diffusers_tiny_keys, _unpatchify,
    ),
    # unmodified mirror of madebyollin/taehv safetensors/taeh3.safetensors (sha256 4fd022bf…4c13); the runner hands
    # it the x0 estimate as one latent frame [B, 24, 1, H, W], in the normalized space the sampler works in
    "minimax_h3_image": _Spec(
        "OzzyGT/taeh3", "taeh3.safetensors", "1b25d92b4791bcadf87a690543800a52b75ee1fb",
        lambda: _taew_decoder(24, patch=2), _taew_keys, lambda x: x[:, :, -1], _decode_taew, upscale=16,
    ),
}  # fmt: skip

_lock = threading.Lock()
_loaded: dict[tuple[str, str, torch.dtype], Callable[[torch.Tensor], torch.Tensor]] = {}


def _make(spec: _Spec, model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """latents as the pipeline holds them -> [H, W, 3] uint8 image, at most MAX_SIDE pixels."""
    param = next(model.parameters())

    @torch.inference_mode()
    def decode(latents: torch.Tensor) -> torch.Tensor:
        x = spec.prepare(latents[:1].to(param))
        limit = MAX_SIDE // spec.upscale
        if max(x.shape[-2:]) > limit:
            scale = limit / max(x.shape[-2:])
            x = F.interpolate(x, size=(round(x.shape[-2] * scale), round(x.shape[-1] * scale)), mode="area")
        # finish on the GPU: CPU torch ops wake OpenMP workers that then spin, ~8 cores busy at one preview per step
        return spec.decode(model, x)[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous()

    return decode


def decoder(
    arch: str, device: str, dtype: torch.dtype, on_status: models.OnStatus | None = None
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Load (downloading once) the architecture's tiny decoder; None if it is unavailable."""
    spec = SPECS.get(arch)
    if spec is None:
        return None
    key = (spec.repo, device, dtype)
    with _lock:
        if key in _loaded:
            return _loaded[key]
        _loaded.clear()  # keep only the current model / GPU's decoder in VRAM; reloading one is cheap
        try:
            if on_status:
                on_status("loading_preview_decoder")
            path = hf_hub_download(spec.repo, spec.filename, revision=spec.revision)
            model = spec.build()
            model.load_state_dict(spec.keys(load_file(path)))
            model.to(device, dtype).eval().requires_grad_(False)
        except Exception:  # a missing preview must never fail the generation itself
            log.exception("preview decoder for %s unavailable", arch)
            return None
        _loaded[key] = _make(spec, model)
        return _loaded[key]


def to_data_url(image: torch.Tensor) -> str:
    """[H, W, 3] uint8 on the CPU -> JPEG data URL."""
    buf = io.BytesIO()
    Image.fromarray(image.numpy()).save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
