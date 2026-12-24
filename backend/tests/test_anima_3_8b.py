from types import SimpleNamespace

import pytest
import torch
from accelerate import init_empty_weights
from diffusers.models import AnimaTextConditioner

from better_diffusion_ui import engine
from better_diffusion_ui.pipelines import anima_3_8b


def test_anima_v2_context_runs_positive_and_negative_conditioning() -> None:
    torch.manual_seed(0)
    with init_empty_weights():
        transformer = anima_3_8b.Anima38BTransformer(
            num_layers=1,
            num_attention_heads=2,
            attention_head_dim=16,
            in_channels=4,
            out_channels=4,
            patch_size=(1, 2, 2),
            rope_scale=(1.0, 4.0, 4.0),
            extra_pos_embed_type=None,
        )
    transformer.prompts = []
    transformer.semantic = []
    transformer.llm_adapter = AnimaTextConditioner(num_layers=1, target_vocab_size=32, min_sequence_length=4)
    conn = anima_3_8b.SemanticConnector(blocks=1)
    conn.semantic_resampler = anima_3_8b._SemanticResampler(queries=2, blocks=1, dim=32, heads=2, mlp_dim=64)
    transformer.anima_v2_connector = conn
    for param in transformer.anima_v2_connector.parameters():
        torch.nn.init.normal_(param, std=0.02)

    pos_idx = transformer.add_prompt(
        source=torch.randn(1, 3, 1024),
        target_ids=torch.tensor([[1, 2]]),
        target_mask=torch.ones(1, 2, dtype=torch.bool),
        source_mask=torch.ones(1, 3, dtype=torch.bool),
    )
    transformer.prompts[int(pos_idx[0, 0, 0])]["semantic"] = [torch.randn(1, 3, 2560) for _ in range(4)]
    neg_idx = transformer.add_prompt(
        source=torch.randn(1, 3, 1024),
        target_ids=torch.tensor([[1, 2]]),
        target_mask=torch.ones(1, 2, dtype=torch.bool),
        source_mask=torch.ones(1, 3, dtype=torch.bool),
    )

    with torch.inference_mode():
        out_t1 = transformer.context(torch.tensor([0.2, 0.2]), torch.cat([pos_idx, neg_idx]))
        out_t2 = transformer.context(torch.tensor([0.8, 0.8]), torch.cat([pos_idx, neg_idx]))

    assert out_t1.shape == (2, 4, 1024)
    assert torch.isfinite(out_t1).all()
    assert not torch.equal(out_t1[0], out_t2[0])  # timestep-dependent semantic resampler
    assert torch.equal(out_t1[1], out_t2[1])  # negative keeps native timestep-free conditioning

    transformer.prompts[int(neg_idx[0, 0, 0])]["weights"] = torch.tensor([2.0])
    with torch.inference_mode():
        weighted = transformer.context(torch.tensor([0.2, 0.2]), torch.cat([pos_idx, neg_idx]))
    torch.testing.assert_close(weighted[1], out_t1[1] * torch.tensor([2.0, 1.0, 1.0, 1.0])[:, None])
    torch.testing.assert_close(weighted[0], out_t1[0])

    repeated = pos_idx.expand(3, -1, -1)
    transformer._uniform_timestep = True
    with torch.inference_mode():
        uniform_out = transformer.context(torch.full((3,), 0.2), repeated)
    assert uniform_out.shape == (3, 4, 1024)
    torch.testing.assert_close(uniform_out, out_t1[0:1].expand(3, -1, -1))

    transformer._uniform_timestep = False
    with torch.inference_mode():
        varied_out = transformer.context(torch.tensor([0.2, 0.5, 0.8]), repeated)
    torch.testing.assert_close(varied_out[0], out_t1[0])
    torch.testing.assert_close(varied_out[2], out_t2[0])


def test_exact_timestep_step_preserves_fp32_precision(monkeypatch) -> None:
    monkeypatch.setattr(
        anima_3_8b.AnimaLoopBeforeDenoiser,
        "__call__",
        lambda self, comp, block_state, i, t: (comp, block_state),
    )
    step = anima_3_8b._ExactTimestepStep()
    t = torch.tensor(333.0, dtype=torch.bfloat16)
    components = SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)))
    block_state = SimpleNamespace(latents=torch.zeros(2, 16, 1, 4, 4, dtype=torch.bfloat16), timestep=None)

    _, out = step(components, block_state, 0, t)

    assert out.timestep.dtype == torch.float32
    torch.testing.assert_close(out.timestep, torch.full((2,), t.float() / 1000.0))


def test_anima_38_runner_offloads_hooks_if_semantic_encoding_fails(monkeypatch) -> None:
    offloads = 0

    class FakeHook:
        def offload(self) -> None:
            nonlocal offloads
            offloads += 1

    transformer = SimpleNamespace(prompts=["stale"], semantic=["stale"])
    pipe = SimpleNamespace(transformer=transformer)
    runner = anima_3_8b.Anima38BRunner(pipe, "cpu", [FakeHook()], None, None, anima_3_8b._BindSemanticStep())
    encoded = []

    def encode_semantic(_encoder, _tokenizer, text, _device):
        encoded.append(text)
        raise RuntimeError("oom")

    monkeypatch.setattr(anima_3_8b, "encode_semantic", encode_semantic)
    params = engine.GenerateParams(
        architecture="anima_3_8b",
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "text_encoder_2": "c.safetensors",
            "vae": "d.safetensors",
        },
        prompt="(cat:1.2) [hat]",
        a1111_prompt=True,
    )

    with pytest.raises(RuntimeError, match="oom"):
        runner.generate(params, on_step=lambda _: None, cancelled=lambda: False)

    assert encoded == ["cat hat"]  # Qwen3.5 never sees the syntax
    assert offloads == 1
    assert transformer.prompts == [] and transformer.semantic == []


def test_anima_38_runner_caches_semantic_and_offloads_hook(monkeypatch) -> None:
    events: list[tuple] = []

    class FakeHook:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def offload(self) -> None:
            events.append(("offload", self.idx))

    transformer = SimpleNamespace(prompts=[], semantic=[], _prompt_slots=[])
    pipe = SimpleNamespace(transformer=transformer)
    runner = anima_3_8b.Anima38BRunner(
        pipe, "cpu", [FakeHook(0), FakeHook(1)], None, None, anima_3_8b._BindSemanticStep()
    )

    def fake_encode(_encoder, _tokenizer, text, _device):
        events.append(("encode", text))
        return [torch.full((1, 2, 4), float(len(text)))]

    def fake_super_generate(self, p, on_step, cancelled, **kwargs):
        events.append(("super", len(transformer.semantic)))
        return [], {}

    monkeypatch.setattr(anima_3_8b, "encode_semantic", fake_encode)
    monkeypatch.setattr(anima_3_8b.anima.AnimaRunner, "generate", fake_super_generate)

    params = engine.GenerateParams(
        architecture="anima_3_8b",
        components={
            "diffusion_model": "a.safetensors",
            "text_encoder": "b.safetensors",
            "text_encoder_2": "c.safetensors",
            "vae": "d.safetensors",
        },
        prompt="(cat:1.2)",
        a1111_prompt=True,
    )

    statuses: list[str] = []
    runner.generate(params, on_step=lambda _: None, cancelled=lambda: False, on_status=statuses.append)
    assert statuses == ["encoding_prompt"]
    # text_encoder_2 hook (0) offloads immediately after encode_semantic, before super().generate
    assert events == [("encode", "cat"), ("offload", 0), ("super", 1)]

    # Changing only A1111 weight keeps the same plain prompt and hits the semantic cache
    events.clear()
    statuses.clear()
    runner.generate(
        params.model_copy(update={"prompt": "(cat:1.5)"}),
        on_step=lambda _: None,
        cancelled=lambda: False,
        on_status=statuses.append,
    )
    assert statuses == []
    assert events == [("super", 1)]

    # Changing the plain prompt re-runs encode_semantic and offloads hook 0 again
    events.clear()
    statuses.clear()
    runner.generate(
        params.model_copy(update={"prompt": "dog"}),
        on_step=lambda _: None,
        cancelled=lambda: False,
        on_status=statuses.append,
    )
    assert statuses == ["encoding_prompt"]
    assert events == [("encode", "dog"), ("offload", 0), ("super", 1)]
