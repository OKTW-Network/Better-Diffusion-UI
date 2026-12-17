import base64
import io

import pytest
import torch
from PIL import Image

from better_diffusion_ui import preview


@pytest.mark.parametrize(
    ("arch", "latent_shape", "image_hw"),
    [
        ("sdxl", (1, 4, 16, 12), (128, 96)),
        ("sdxl", (1, 4, 96, 128), (384, 512)),  # capped at MAX_SIDE
        ("anima", (1, 16, 1, 8, 8), (64, 64)),  # video latent [B, C, T, H, W]
        ("moss_image", (1, 128, 4, 6), (64, 96)),  # FLUX.2 patchified, 16x downscale
        ("minimax_h3_image", (1, 24, 1, 4, 6), (64, 96)),  # 16x, one latent frame
        ("minimax_h3_image", (1, 24, 1, 96, 128), (384, 512)),  # capped at MAX_SIDE
    ],
)
def test_preview_decoders_map_pipeline_latents_to_images(arch, latent_shape, image_hw):
    spec = preview.SPECS[arch]
    decode = preview._make(spec, spec.build().eval())
    image = decode(torch.randn(latent_shape))
    assert image.shape == (*image_hw, 3)
    assert image.dtype == torch.uint8

    url = preview.to_data_url(image)
    assert url.startswith("data:image/jpeg;base64,")
    jpeg = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert jpeg.size == (image_hw[1], image_hw[0])


def test_preview_decoder_failure_returns_none(monkeypatch):
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(preview, "hf_hub_download", offline)
    monkeypatch.setattr(preview, "_loaded", {})
    assert preview.decoder("sdxl", "cpu", torch.float32) is None
    assert preview.decoder("unknown", "cpu", torch.float32) is None


@pytest.mark.parametrize(("arch", "device"), [("anima", "cuda:0"), ("sdxl", "cuda:1")])
def test_preview_decoder_drops_previous_decoder(monkeypatch, arch, device):
    sdxl = (preview.SPECS["sdxl"].repo, "cuda:0", torch.float16)
    monkeypatch.setattr(preview, "_loaded", {sdxl: "sdxl decoder"})
    monkeypatch.setattr(preview, "hf_hub_download", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))

    assert preview.decoder("sdxl", "cuda:0", torch.float16) == "sdxl decoder"
    preview.decoder(arch, device, torch.float16)  # another model or another GPU
    assert preview._loaded == {}
