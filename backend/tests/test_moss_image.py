import torch

from better_diffusion_ui.vendor.pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer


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
