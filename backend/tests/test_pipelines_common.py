from types import SimpleNamespace

import pytest
import torch

from better_diffusion_ui.pipelines.common import apply_group_offload, instantiate_and_load


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(4)
        self.proj = torch.nn.Linear(4, 4)


class _Model(torch.nn.Module):
    _keep_in_fp32_modules = ["norm"]

    def __init__(self) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block()])
        self.norm_out = torch.nn.Linear(4, 4)


def test_instantiate_and_load_keeps_fp32_modules() -> None:
    not_bf16_representable = 1 + 2**-10
    model = instantiate_and_load(
        _Model,
        lambda m: {
            k: torch.full_like(v, not_bf16_representable, device="cpu")
            for k, v in m.state_dict().items()
        },
        torch.bfloat16,
        "test",
    )

    dtypes = {name: p.dtype for name, p in model.named_parameters()}
    assert dtypes["blocks.0.norm.weight"] == torch.float32
    assert (model.blocks[0].norm.weight == not_bf16_representable).all()
    assert dtypes["blocks.0.proj.weight"] == torch.bfloat16
    assert dtypes["norm_out.weight"] == torch.bfloat16


class _ConvReadingLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1d = torch.nn.Conv1d(4, 4, 3, groups=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.conv1d(x, self.conv1d.weight, groups=4)  # like Qwen3.5 linear attention


class _TextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_ConvReadingLayer()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers[0](x)


@pytest.mark.skipif(not torch.accelerator.is_available(), reason="needs a GPU")
def test_group_offload_onloads_text_encoder_weights_read_without_calling_module() -> None:
    device = torch.accelerator.current_accelerator()
    encoder = _TextEncoder()
    apply_group_offload(SimpleNamespace(components={"text_encoder": encoder}), device)
    with torch.inference_mode():
        assert encoder(torch.ones(1, 4, 5, device=device)).device.type == device.type
