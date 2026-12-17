from types import SimpleNamespace

import pytest
import torch

from better_diffusion_ui import engine
from better_diffusion_ui.pipelines import moss_image
from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer


@pytest.mark.skipif(not torch.xpu.is_available(), reason="needs an Intel GPU")
def test_transformer_on_xpu_matches_cpu() -> None:
    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=8, freq_dim=4, latent_channels=4
    ).eval()
    latents, t, text = torch.randn(1, 4, 3, 2), torch.tensor([700.0]), torch.randn(1, 5, 8)

    with torch.no_grad():
        expected = model(latents, t, text).sample
        actual = model.to("xpu")(latents.to("xpu"), t.to("xpu"), text.to("xpu")).sample

    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)


def test_guidance_branches_in_one_forward_match_separate_forwards() -> None:
    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=3, text_dim=8, freq_dim=4, latent_channels=4
    )
    pipe = MOSSImagePipeline(model.eval(), MOSSImageScheduler())
    latents, t = torch.randn(1, 4, 3, 2), torch.tensor(700.0)
    pos, neg = torch.randn(1, 5, 8), torch.randn(1, 2, 8)
    pos_mask, neg_mask = torch.ones(1, 5, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)

    with torch.no_grad():
        batched = pipe._predict(latents, t, [(pos, pos_mask, ()), (neg, neg_mask, {1}), (pos, pos_mask, {0, 1})])
        separate = torch.cat(
            [
                model(latents, t, pos, pos_mask).sample,
                model(latents, t, neg, neg_mask, skip_layers=[1]).sample,
                model(latents, t, pos, pos_mask, skip_layers=[0, 1]).sample,
            ]
        )

    torch.testing.assert_close(batched, separate)


def test_prefix_mask_fast_path_matches_boolean_mask_fallback() -> None:
    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=8, freq_dim=4, latent_channels=4
    )
    pipe = MOSSImagePipeline(model.eval(), MOSSImageScheduler())
    latents = torch.randn(1, 4, 2, 2)
    pos = torch.randn(1, 5, 8)
    neg = torch.randn(1, 4, 8)
    prefix_mask = torch.tensor([[True, True, True, False, False]])
    neg_mask = torch.tensor([[True, True, False, False]])
    non_prefix_pos = torch.cat([pos[:, :2], torch.zeros(1, 1, 8), pos[:, 2:3], pos[:, 3:4]], dim=1)
    non_prefix_mask = torch.tensor([[True, True, False, True, False]])

    seen: list[list[int] | None] = []
    orig_forward = model.forward

    def spy_forward(*args, **kwargs):
        seen.append(kwargs.get("text_lengths"))
        return orig_forward(*args, **kwargs)

    model.forward = spy_forward
    fast_out = pipe(
        latents=latents.clone(),
        prompt_embeds=pos,
        prompt_attention_mask=prefix_mask,
        negative_prompt_embeds=neg,
        negative_prompt_attention_mask=neg_mask,
        height=32,
        width=32,
        num_inference_steps=2,
        guidance_scale=3.0,
        uncond_skip_layers=[1],
        output_type="latent",
        return_dict=False,
    )[0]
    fallback_out = pipe(
        latents=latents.clone(),
        prompt_embeds=non_prefix_pos,
        prompt_attention_mask=non_prefix_mask,
        negative_prompt_embeds=neg,
        negative_prompt_attention_mask=neg_mask,
        height=32,
        width=32,
        num_inference_steps=2,
        guidance_scale=3.0,
        uncond_skip_layers=[1],
        output_type="latent",
        return_dict=False,
    )[0]

    assert seen == [[3, 2], [3, 2], None, None]
    torch.testing.assert_close(fast_out, fallback_out)


def test_moss_runner_wires_prompt_cache() -> None:
    model = MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=1, text_dim=8, freq_dim=4, latent_channels=4
    )
    pipe = MOSSImagePipeline(model.eval(), MOSSImageScheduler())
    pipe.vae = SimpleNamespace(
        dtype=torch.float32,
        bn=SimpleNamespace(running_var=torch.ones(4), running_mean=torch.zeros(4)),
        config=SimpleNamespace(batch_norm_eps=1e-5),
        decode=lambda z, return_dict=False: (torch.zeros(1, 3, z.shape[-2] * 2, z.shape[-1] * 2),),
    )

    encoded: list[str] = []

    def fake_encode(prompt, max_sequence_length=4096):
        key = prompt if isinstance(prompt, str) else prompt[0]
        encoded.append(key)
        return torch.full((1, 2, 8), float(len(key))), torch.ones(1, 2, dtype=torch.bool)

    pipe.encode_prompt = fake_encode
    runner = moss_image.MossImageRunner(pipe, "cpu")
    params = engine.GenerateParams(
        architecture="moss_image",
        components={"diffusion_model": "a.safetensors", "text_encoder": "b.safetensors", "vae": "c.safetensors"},
        prompt="cat",
        negative_prompt="blurry",
        width=256,
        height=256,
        steps=1,
        cfg=3.0,
        seed=1,
        skip_layers=[],
    )

    statuses: list[str] = []
    runner.generate(params, on_step=lambda _: None, cancelled=lambda: False, on_status=statuses.append)
    assert encoded == ["cat", "blurry"] and "encoding_prompt" in statuses

    encoded.clear()
    statuses.clear()
    runner.generate(
        params.model_copy(update={"seed": 2}),
        on_step=lambda _: None,
        cancelled=lambda: False,
        on_status=statuses.append,
    )
    assert encoded == [] and "encoding_prompt" not in statuses
