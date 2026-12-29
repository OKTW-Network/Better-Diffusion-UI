import math
from functools import wraps
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import Krea2Pipeline, UNet2DConditionModel
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from torch import nn

from better_diffusion_ui import engine, library, models, schemas, settings
from better_diffusion_ui.pipelines import (
    anima,
    anima_3_8b,
    cache,
    calibration,
    krea2,
    moss_image,
    quant,
    schedulers,
    sdxl,
    z_image,
)
from tests.test_krea2 import _pipe
from tests.test_z_image import _pipe as z_image_pipe


@pytest.fixture(autouse=True)
def _inference_mode():
    torch.manual_seed(0)
    with torch.inference_mode():
        yield


def test_forecast_weights_reproduce_the_curves_they_model():
    steps = [0, 1, 4]
    line = lambda s: 2 * np.asarray(s) + 1
    for order in (1, 2):
        assert math.isclose(cache.taylor_weights(steps, 6, order) @ line(steps), line(6))
    # sigma^i * H_i(sigma * k) is k itself for i = 1, sigma^2 = 1/2
    np.testing.assert_allclose(
        cache.hermite_weights(steps, 6, 1, math.sqrt(0.5)), cache.taylor_weights(steps, 6, 1), atol=1e-12
    )

    # fewer kept runs than the order needs
    assert cache.taylor_weights([3], 5, 3).tolist() == cache.hermite_weights([3], 5, 3, 0.5).tolist() == [1]
    np.testing.assert_allclose(cache.taylor_weights([1, 4], 6, 3), cache.taylor_weights([1, 4], 6, 1))

    quartic = np.polynomial.Polynomial([1, -2, 0.5, 0.3, -0.02])
    kept = np.arange(0, 12, 2)
    weights = cache.spectral_weights(kept, 12, total=14, degree=4, ridge=1e-9)
    assert math.isclose(weights @ quartic(kept), quartic(12), rel_tol=1e-5)

    # unpenalized T0 and T1 preserve linear trends even on a left-skewed window with default ridge
    skewed = [3, 4, 5, 7, 9, 12, 16, 21]
    assert math.isclose(cache.spectral_weights(skewed, 25, total=30, degree=4, ridge=0.1) @ line(skewed), line(25))
    assert cache.spectral_weights([3], 5, total=14, degree=4, ridge=0.1).tolist() == [1.0]
    assert math.isclose(cache.spectral_weights([1, 4], 6, total=14, degree=1, ridge=0.1) @ line([1, 4]), line(6))


def _krea2(_monkeypatch):
    dit = _pipe().transformer
    text, ids = torch.randn(2, 5, 3, 16), Krea2Pipeline.prepare_position_ids(5, 2, 3, torch.device("cpu"))

    def call(x, t):
        return dit(
            hidden_states=x, encoder_hidden_states=text, timestep=torch.full((2,), t / 1000), position_ids=ids
        ).sample

    return dit, krea2._SEAM, call, torch.randn(2, 6, 64), dit.transformer_blocks[0], dit.time_embed


def _z_image(_monkeypatch):
    dit = z_image_pipe().transformer
    captions = [torch.randn(40, 16), torch.randn(7, 16)]  # guidance pads the shorter prompt

    def call(x, t):
        return torch.stack([*dit(list(x), torch.full((2,), 1 - t / 1000), captions, return_dict=False)[0]])

    return dit, z_image._SEAM, call, torch.randn(2, 16, 1, 6, 10), dit.layers[0], dit.t_embedder


def _anima_3_8b(monkeypatch):
    for name in ("AnimaTextConditioner", "SemanticConnector"):
        monkeypatch.setattr(anima_3_8b, name, nn.Identity)
    dit = anima_3_8b.Anima38BTransformer(
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        patch_size=(1, 2, 2),
        rope_scale=(1.0, 4.0, 4.0),
        extra_pos_embed_type=None,
    )
    text = torch.randn(2, 5, 1024)
    conditioner = nn.Identity()  # counts context() calls, which only the blocks need
    dit.context = lambda *_: conditioner(text)

    def call(x, t):
        padding = torch.zeros(1, 1, *x.shape[-2:])
        return dit(
            hidden_states=x,
            timestep=torch.full((2,), t / 1000),
            encoder_hidden_states=text,
            padding_mask=padding,
            return_dict=False,
        )[0]

    return dit, anima.CACHE_SEAM, call, torch.randn(2, 4, 1, 4, 6), conditioner, dit.time_embed


def _moss(_monkeypatch):
    dit = moss_image.MOSSImageTransformer(
        dim=16, ffn_dim=32, num_heads=2, num_layers=2, text_dim=8, freq_dim=4, latent_channels=4
    )
    text = torch.randn(2, 5, 8)
    # [B, S] with one row padded, and different skipped layers, as guidance batches them
    mask = torch.tensor([[True] * 5, [True] * 2 + [False] * 3])

    def call(x, t):
        return dit(x, torch.tensor(t), text, mask, sample_skip_layers=[(), {1}]).sample

    return dit, moss_image._SEAM, call, torch.randn(2, 4, 4, 6), dit.layers[0], dit.time_embedding


def _sdxl(_monkeypatch):
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=2,
        cross_attention_dim=16,
        attention_head_dim=4,
        norm_num_groups=8,
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=4,
        projection_class_embeddings_input_dim=20,
    ).eval()
    text, added = torch.randn(2, 5, 16), {"text_embeds": torch.randn(2, 16), "time_ids": torch.randn(2, 1)}

    def call(x, t):
        return unet(
            x,
            torch.tensor(t),
            encoder_hidden_states=text,
            added_cond_kwargs=added,
            timestep_cond=None,
            return_dict=False,
        )[0]

    return unet, sdxl._SEAM, call, torch.randn(2, 4, 8, 12), unet.mid_block, unet.time_embedding


def _scheduler(*timesteps):
    return SimpleNamespace(timesteps=torch.tensor(timesteps), step=lambda _out, _t, sample: sample)


_TAYLOR = schemas.TaylorSeerCache(method="taylorseer", warmup=1, tail=0, interval=10)


@pytest.mark.parametrize(
    ("build", "options"),
    [
        (_krea2, _TAYLOR),
        (_z_image, _TAYLOR),
        (_anima_3_8b, _TAYLOR),
        (_moss, _TAYLOR),
        *(
            (_sdxl, schemas.DeepCacheCache(method="deepcache", warmup=1, tail=0, interval=10, branch=b))
            for b in range(3)
        ),
    ],
)
def test_skipped_steps_match_the_whole_denoiser(monkeypatch, build, options):
    denoiser, seam, call, x, block, time_embedding = build(monkeypatch)
    runs, embeddings = [], []
    block.register_forward_hook(lambda *_: runs.append(1))
    time_embedding.register_forward_hook(lambda _m, _a, out: embeddings.append(out[0] if type(out) is tuple else out))
    t = 700.0
    expected = call(x, t)
    denoiser_cache = cache.DenoiserCache(denoiser, seam, "test")
    torch.testing.assert_close(denoiser_cache.time_embeddings(torch.tensor([t])), embeddings[0][:1])

    scheduler = _scheduler(900.0, 800.0)
    runs.clear()
    with cache.attach(denoiser_cache, options, scheduler):
        whole = call(x, t)
        scheduler.step(whole, 900.0, x)
        assert len(runs) == 1
        skipped = call(x, t)
        scheduler.step(skipped, 800.0, x)
        assert len(runs) == 1
    after = call(x, t)

    assert torch.equal(whole, expected)
    torch.testing.assert_close(skipped, expected, rtol=1e-4, atol=1e-5)
    assert torch.equal(after, expected) and len(runs) == 2


def test_compiled_denoiser_notices_the_cache_being_turned_on_and_off(monkeypatch):
    """torch.compile ignores hooks added after the first call, so nothing was recorded."""
    dit, seam, call, x, *_ = _krea2(monkeypatch)
    expected = call(x, 700.0)
    dit.compile(backend="eager")
    denoiser_cache = cache.DenoiserCache(dit, seam, "test")

    def run(options):
        scheduler, outs = _scheduler(900.0, 800.0), []
        with cache.attach(denoiser_cache, options, scheduler):
            for t in (900.0, 800.0):
                outs.append(call(x, 700.0))
                scheduler.step(outs[-1], t, x)
        return outs

    for options in (None, _TAYLOR, None):
        for out in run(options):
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "fmt, tensors",
    [
        ("int8_tensorwise", {"weight": torch.ones(128, 256, dtype=torch.int8), "weight_scale": torch.tensor(0.5)}),
        (
            "nvfp4",
            {
                "weight": torch.full((128, 128), 0x22, dtype=torch.uint8),
                "weight_scale": torch.full((2048,), 0.5).to(torch.float8_e4m3fn),
                "weight_scale_2": torch.tensor(1.0),
            },
        ),
    ],
)
def test_quantized_timestep_embedding_runs_on_the_cpu(fmt, tensors):
    """Its weight came out in the dtype it was loaded for, not the timesteps' fp32, and float() broke FP8 scales."""
    layer = quant.QuantLinear(quant.QuantWeight("time", {"format": fmt}, tensors), torch.bfloat16, None)
    seam = SimpleNamespace(time_module=lambda dit: dit, time_embedding=lambda embed, t: embed(t))
    timesteps = torch.rand(20, 256)
    torch.testing.assert_close(
        cache.DenoiserCache(layer, seam, "test").time_embeddings(timesteps), timesteps @ torch.full((256, 128), 0.5)
    )


def test_cached_generation_with_torch_compile_reports_its_graphs(monkeypatch):
    """Resetting torch.compile mid-generation dropped the engine's compile callbacks, and removing them raised."""
    dit, seam, call, x, *_ = _krea2(monkeypatch)
    dit.compile(backend="eager")

    class Runner:
        pipe, device = SimpleNamespace(), "cpu"
        denoiser_cache = cache.DenoiserCache(dit, seam, "test")

        def generate(self, p, *_args, **_kwargs):
            scheduler = _scheduler(900.0, 800.0)
            with cache.attach(self.denoiser_cache, p.cache, scheduler):
                scheduler.step(call(x, 700.0), 900.0, x)
            return [], {}

    monkeypatch.setattr(engine, "_load", lambda *_: Runner())
    monkeypatch.setattr(engine.preview, "decoder", lambda *_: None)
    statuses = []
    reporter = SimpleNamespace(
        cancelled=lambda: False,
        status=lambda phase, **_: statuses.append(phase),
        step=None,
        total_steps=None,
        timing=lambda *_: None,
    )
    params = engine.GenerateParams(
        architecture="krea2", components={"diffusion_model": "a.safetensors"}, prompt="cat", cache=_TAYLOR
    )
    engine._generate(params, reporter, settings.SystemSettings())
    assert "compiling" in statuses


def test_calibration_fits_short_runs_and_applies_without_reloading(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    (tmp_path / "sdxl/checkpoint").mkdir(parents=True)
    unet, seam, call, *_ = _sdxl(monkeypatch)
    noise = torch.randn(2, 4, 32, 32)
    whole = []
    unet.mid_block.register_forward_hook(lambda *_: whole.append(1))

    class Runner:
        pipe, device = SimpleNamespace(), "cpu"
        denoiser_cache = cache.DenoiserCache(unet, seam, "test")

        def generate(self, p, *_args, **_kwargs):
            scheduler = _scheduler(*(1000.0 * (1 - i / p.steps) for i in range(p.steps)))
            x = noise
            with cache.attach(self.denoiser_cache, p.cache, scheduler):
                for t in scheduler.timesteps:
                    x = 0.9 * scheduler.step(call(x, t.item()), t, x)
            return [], {}

    runner = Runner()
    monkeypatch.setattr(engine, "_load", lambda *_: runner)
    monkeypatch.setattr(engine.preview, "decoder", lambda *_: None)
    noop = lambda *_args, **_kwargs: None
    reporter = SimpleNamespace(
        cancelled=lambda: False, status=noop, step=noop, total_steps=noop, start_batch=noop, previews=noop
    )
    system = settings.SystemSettings()
    params = engine.GenerateParams(
        architecture="sdxl",
        components={"checkpoint": "a.safetensors"},
        prompt="cat",
        steps=schemas.MIN_CALIBRATION_STEPS,
    )
    fitted = engine.calibrate(params, reporter, system)
    assert np.shape(fitted.power) == (7,) and np.shape(fitted.drift) == (4, 7)
    assert fitted.steps == params.steps and len(whole) == params.steps * len(schemas.CALIBRATION_PROMPTS)

    def whole_steps(poly):
        library.update_meta(library.denoiser(params), calibration=fitted.model_copy(update={"poly": poly}))
        whole.clear()
        tea = schemas.TeaCache(method="teacache", warmup=2, tail=1, threshold=1)
        engine._generate(params.model_copy(update={"cache": tea}), reporter, system)
        return len(whole)

    assert whole_steps([0.0]) == 3
    assert whole_steps([5.0]) == params.steps

    noise = noise[..., :16, :16]
    whole.clear()
    with pytest.raises(ValueError, match="too small"):
        engine.calibrate(params, reporter, system)
    assert len(whole) == 1


def test_grid_matches_the_pipelines_packing():
    x = torch.randn(2, 6, 64)
    grid = cache.Grid(2, 3)
    assert torch.equal(grid.unpack(x), _pipe()._unpack_latents(x, 32, 48).squeeze(2))
    assert torch.equal(grid.pack(grid.unpack(x)), x)

    moss = torch.randn(2, 16, 4, 6)
    b, c, h, w = moss.shape
    expected = moss.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    patch_grid = cache.Grid()
    assert torch.equal(patch_grid.unpack(moss), expected)
    assert torch.equal(patch_grid.pack(patch_grid.unpack(moss)), moss)


class _Denoiser(nn.Module):
    """Predicts the clean image it is given; what its block adds is the same at every timestep."""

    def __init__(self, space):
        super().__init__()
        self.space, self.embed, self.head = space, nn.Identity(), nn.Identity()
        self.ran = []

    def forward(self, x, t, clean=None):
        hidden = self.embed(x.movedim(1, -1)).flatten(1, 2)
        if clean is not None:
            self.ran.append(float(t))
            hidden = hidden + clean.movedim(1, -1).flatten(1, 2)
        clean = self.head(hidden).unflatten(1, x.shape[-2:]).movedim(-1, 1) - x
        return Transformer2DModelOutput(sample=self.space.output(clean, x, float(t)))


_FAKE_SEAM = cache.Seam(
    tap=cache.tap_between("embed", "head"),
    shallow=lambda denoiser, _tap, x, t, _clean: denoiser.forward(x, t).sample,
    time_module=lambda denoiser: denoiser.embed,
    time_embedding=lambda _embed, t: t[:, None],
)
_STEPS = 12
_CFG = 5.0


def _flow(sampler):
    scheduler = schedulers.make_shifted_flow_scheduler(sampler, "Simple", 3.0)
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / _STEPS, _STEPS))
    return scheduler, cache.Space()


def _diffusion(sampler, v_pred=False):
    scheduler = sdxl._make_scheduler(sampler, "Automatic", v_pred)
    scheduler.set_timesteps(_STEPS)
    return scheduler, sdxl._latent_space(scheduler)


def _sample(scheduler, space, options, clean_at):
    """The clean image each scheduler.step saw, and the timesteps whose blocks ran, once per guidance branch."""
    denoiser, seen = _Denoiser(space), []
    step = scheduler.step

    @wraps(step)
    def recorded(out, t, sample, **kwargs):
        seen.append(space.clean(out, space.scale(sample, t), float(t)))
        return step(out, t, sample, **kwargs)

    scheduler.step = recorded
    latents = torch.randn(1, 4, 8, 12) * getattr(scheduler, "init_noise_sigma", 1.0)
    with cache.attach(cache.DenoiserCache(denoiser, _FAKE_SEAM, "test"), options, scheduler, space=space):
        for t in scheduler.timesteps:
            x = space.scale(latents, t)
            out, *negative = [denoiser(x.expand_as(clean), t, clean)[0][:1] for clean in clean_at(float(t))]
            if negative:
                out = negative[0] + _CFG * (out - negative[0])
            latents = scheduler.step(out, t, latents, return_dict=False)[0]
    return seen, denoiser.ran


_EAGER = [  # settings that skip whenever they may
    schemas.TaylorSeerCache(method="taylorseer", order=2),
    schemas.HiCacheCache(method="hicache"),
    schemas.SpectrumCache(method="spectrum"),
    schemas.TeaCache(method="teacache", threshold=2),
    schemas.SeaCache(method="seacache", threshold=2, order=1),
    schemas.EasyCache(method="easycache", threshold=1),
    schemas.SpecKCastCache(method="speckcast", threshold=2),
    schemas.DeepCacheCache(method="deepcache"),
]


@pytest.mark.parametrize("options", _EAGER, ids=lambda o: o.method)
@pytest.mark.parametrize(
    "make",
    [
        lambda: _flow("Euler"),
        lambda: _flow("Heun"),
        lambda: _diffusion("Euler"),
        lambda: _diffusion("Euler", v_pred=True),
        lambda: _diffusion("PLMS"),
    ],
    ids=["flow-euler", "flow-heun", "eps-euler", "v-euler", "eps-plms"],
)
@pytest.mark.parametrize("branches", [1, 2])
def test_every_method_keeps_a_steady_clean_image(options, make, branches):
    """Heun and PLMS evaluate a timestep twice; guidance branches must not mix their features."""
    cleans = [torch.randn(1, 4, 8, 12) for _ in range(branches)]
    expected = cleans[-1] + _CFG * (cleans[0] - cleans[-1])
    scheduler, space = make()
    calls = len(scheduler.timesteps) * branches

    seen, ran = _sample(scheduler, space, options, lambda _t: cleans)
    assert 0 < len(ran) < calls
    for clean in seen:
        torch.testing.assert_close(clean, expected, rtol=0, atol=2e-2)

    if hasattr(options, "threshold"):
        _, ran = _sample(*make(), options.model_copy(update={"threshold": 0.0}), lambda _t: cleans)
        assert len(ran) == calls


def test_interval_counts_from_the_last_whole_step():
    scheduler, space = _flow("Euler")
    options = schemas.TaylorSeerCache(method="taylorseer", warmup=3, tail=1, interval=3)
    _, ran = _sample(scheduler, space, options, lambda _t: [torch.randn(1, 4, 8, 12)])
    assert [scheduler.timesteps.tolist().index(t) for t in ran] == [0, 1, 2, 5, 8, 11]


def test_speckcast_follows_a_drifting_clean_image():
    start, drift = torch.randn(2, 1, 4, 8, 12)
    at = lambda t: start + drift * (1 - t / 1000)
    scheduler, space = _flow("Euler")
    options = schemas.SpecKCastCache(method="speckcast", threshold=2, max_skip=2)
    seen, ran = _sample(scheduler, space, options, lambda t: [at(t)])

    forecast, held = 0.0, 0.0
    for t, clean in zip(scheduler.timesteps.tolist(), seen, strict=True):
        if t not in ran:
            forecast += (clean - at(t)).abs().mean().item()
            held += (at(min(r for r in ran if r > t)) - at(t)).abs().mean().item()
    assert 0 < forecast < held


def test_speckcast_runs_more_often_when_its_forecasts_miss():
    start = torch.randn(1, 4, 8, 12)
    options = schemas.SpecKCastCache(method="speckcast", warmup=4, threshold=0.1)

    def runs(jitter):
        return len(_sample(*_flow("Euler"), options, lambda _t: [start + jitter * torch.randn_like(start)])[1])

    assert runs(0.0) < runs(0.15)


def test_speckcast_damps_inactive_band_jitter_and_avoids_step1_overshoot():
    sigmas = np.linspace(1.0, 1 / 30, 30)
    levels = [(1 - s, s) for s in np.minimum(3 * sigmas / (1 + 2 * sigmas), 1 - 1e-6)]
    cal = cache._IDENTITY._replace(power=(500.0, 30.0, 6.0, 1.0, 0.2, 0.03, 0.01))
    gate = cache._SpectralForecast(schemas.SpecKCastCache(method="speckcast", warmup=3), levels, cal)

    # Unit-slope ramp in band 0 + alternating jitter in band 6
    base = torch.zeros(1, 1, 32, 32)
    dct = cache._DCT.of(base)
    bands = cache.frequency_bands(dct)
    b0, b6 = bands == 0, bands == 6
    clock = np.cumsum(gate.deltas, axis=0) - gate.deltas[0]

    def frame(step: int) -> torch.Tensor:
        z = torch.zeros(1, 1, 32, 32)
        z[:, :, b0] = float(clock[step, 0])
        z[:, :, b6] = 0.02 * (1 if step % 2 else -1)
        return dct.inverse(z)

    for step in range(2):
        gate.due(step, base)
        obs = frame(step)
        gate.observe(obs, True)
    # Observed values must be anchored exactly (no stale blending / ghosting even in inactive high-frequency bands)
    torch.testing.assert_close(gate.mean, dct.forward(obs), rtol=0, atol=1e-5)
    assert gate.velocity[:, :, b0].mean().item() <= 1.0

    for step in range(2, 6):
        gate.due(step, base)
        pred = gate.forecast(True)
    assert dct.forward(pred)[:, :, b6].abs().max().item() < 0.08


def test_speckcast_updates_kappa_only_after_skips_and_keeps_risk_smooth_across_quarters():
    """Consecutive observations must not pollute kappa, and quarter transitions keep risk_p well-behaved."""
    levels = [(1 - s, s) for s in np.linspace(0.95, 0.1, 16)]
    drift = ((1000.0,) * 7, (10.0,) * 7, (1.0,) * 7, (0.1,) * 7)
    cal = cache._IDENTITY._replace(drift=drift)
    gate = cache._SpectralForecast(schemas.SpecKCastCache(method="speckcast", warmup=4, threshold=2.0), levels, cal)
    x = torch.randn(1, 4, 16, 16)

    # Consecutive steps (gap == 1) must not produce innovations or alter kappa, matching calibration
    for step in range(4):
        gate.due(step, x)
        assert gate.innovation is None
        np.testing.assert_allclose(gate.kappa, 1.0)
        gate.observe(x + step * 5.0, True)
        assert gate.innovation is None

    # Cross from quarter 0 (drift=1000) into quarter 1 (drift=10) right after a compute step
    gate.due(4, x)
    # With rescaling, risk_p[0] uses quarter 1's scale (10), not quarter 0's carried-over p22 (1000)
    assert float(gate.risk_p[0].max()) < 10.0 * float(gate.deltas[4].max()) ** 2

    # Crossing from quarter 1 (drift=10) into quarter 2 (drift=1) mid-skip must NOT shrink accumulated risk_p[0]
    gate.observe(x + 20.0, True)
    for step in range(5, 8):
        gate.due(step, x)
        gate.forecast(True)
    before_boundary = gate.risk_p[0].copy()
    gate.due(8, x)
    assert np.all(gate.risk_p[0] >= before_boundary)

    # Observing after skipped steps (gap > 1) produces an innovation and updates kappa on the next due()
    gate.observe(x + 40.0, True)
    assert gate.innovation is not None
    gate.due(9, x)
    assert not np.allclose(gate.kappa, 1.0)


def test_speckcast_uses_output_on_ode_and_clean_on_stochastic_samplers():
    """Risk units stay aligned with calibrated drift: clean x0 for SDXL (eps/v) and output v for flow."""
    for make, expected_clean, scale_mode in (
        (lambda: _flow("Euler"), False, None),
        (lambda: _diffusion("Euler"), False, "eps_to_x0"),
        (lambda: _diffusion("Euler", v_pred=True), True, None),
        (lambda: _flow("ER SDE"), True, "x0_to_v"),
        (lambda: _diffusion("Euler a"), True, None),
    ):
        scheduler, space = make()
        assert cache.forecasts_clean(space, scheduler) is expected_clean
        run = cache._Run(
            schemas.SpecKCastCache(method="speckcast"),
            cache.DenoiserCache(_Denoiser(space), _FAKE_SEAM, "test"),
            None,
            scheduler,
            space,
            None,
        )
        run._start()
        assert isinstance(run.gate, cache._SpectralForecast)
        a, b = space.levels(float(scheduler.timesteps[-1]))
        if scale_mode == "eps_to_x0":
            assert math.isclose(float(run.gate.error_scale[-1]), (b / a) ** 2, rel_tol=1e-6)
        elif scale_mode == "x0_to_v":
            assert math.isclose(float(run.gate.error_scale[-1]), (1.0 / b) ** 2, rel_tol=1e-6)
        else:
            np.testing.assert_allclose(run.gate.error_scale, 1.0)

    cleans = [torch.randn(1, 4, 8, 12)]
    options = schemas.SpecKCastCache(method="speckcast", warmup=3, threshold=2.0)
    for make in (lambda: _flow("ER SDE"), lambda: _diffusion("Euler a")):
        seen, ran = _sample(*make(), options, lambda _t: cleans)
        assert 0 < len(ran) < _STEPS
        for clean in seen:
            torch.testing.assert_close(clean, cleans[0], rtol=0, atol=2e-2)


def test_calibration_drift_scales_sdxl_epsilon_to_x0_risk_units():
    scheduler, space = _diffusion("Euler")
    timesteps = scheduler.timesteps.float().tolist()
    levels = [space.levels(t) for t in timesteps]
    error_scale = cache.speckcast_error_scale(space, False, levels)
    assert error_scale is not None
    # Constant-amplitude alternating output error yields identical raw eps error across steps
    targets = torch.stack([torch.full((1, 4, 32, 32), 1.0 if i % 2 else -1.0) for i in range(len(levels))])

    def fit(scale):
        recorder = calibration.Recorder()
        recorder.trajectories.append(
            calibration._Trajectory(
                np.zeros(len(levels) - 1), np.zeros(len(levels) - 1), targets[-1], targets, levels, scale
            )
        )
        return recorder._fit_drift(np.ones(7))

    units = fit(error_scale) / fit(None)
    assert units[0, 0] > 10.0 * units[-1, 0]


@pytest.mark.parametrize("options", _EAGER, ids=lambda o: o.method)
@pytest.mark.parametrize(("before", "after"), [(2, 1), (3, 2), (2, 3)])
def test_guidance_changing_mid_run_drops_the_old_features(options, before, after):
    """MOSS-Image denoises its guidance branches as one batch, and skip-layer guidance covers only some steps."""
    cleans = torch.randn(3, 4, 8, 12)
    scheduler, space = _flow("Euler")
    change = scheduler.timesteps[options.warmup].item()
    seen, ran = _sample(scheduler, space, options, lambda t: [cleans[: before if t > change else after]])
    assert change in ran and len(ran) < _STEPS
    for clean in seen:
        torch.testing.assert_close(clean, cleans[:1], rtol=0, atol=2e-2)


def test_spectrum_interval_grows_once_per_step_with_heun():
    options = schemas.SpectrumCache(method="spectrum", warmup=1)
    runs = [
        _sample(*_flow(sampler), options, lambda _t: [torch.zeros(1, 4, 8, 12)])[1] for sampler in ("Euler", "Heun")
    ]
    assert list(dict.fromkeys(runs[1])) == runs[0]


def test_cancelling_restores_the_denoiser_and_scheduler():
    denoiser, x, clean = _Denoiser(cache.Space()), *torch.randn(2, 1, 4, 8, 12)
    scheduler = _scheduler(900.0, 800.0)

    def step(_out, t, sample):
        if t == 800.0:
            raise InterruptedError
        return sample

    scheduler.step = step
    denoiser_cache = cache.DenoiserCache(denoiser, _FAKE_SEAM, "test")
    with pytest.raises(InterruptedError), cache.attach(denoiser_cache, _TAYLOR, scheduler):
        for t in (900.0, 800.0):
            scheduler.step(denoiser(x, t, clean)[0], t, x)
    assert denoiser.ran == [900.0]

    assert scheduler.step is step
    with cache.attach(denoiser_cache, None, scheduler):
        denoiser(x, 800.0, clean)
    assert denoiser.ran == [900.0, 800.0]
