"""Denoiser caches: run the whole denoiser on some steps only and forecast the rest from what those runs produced.

Feature caches keep what the denoiser's blocks add to their input; a skipped step still runs the input and output
layers on the current latents and timestep. SpecKCast instead forecasts the guided clean image and runs nothing.
"""

from __future__ import annotations

import copy
import itertools
import logging
import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from numpy.polynomial import chebyshev, hermite
from torch import nn

from .. import schemas
from .quant import QuantLinear
from .runtime import to_device_unqueued

log = logging.getLogger(__name__)


class Calibration(NamedTuple):
    """Fitted to one architecture by scripts/calibrate_cache.py; schemas.CacheCalibration is one model's own."""

    # TeaCache: relative change of the timestep embedding -> of the denoiser output, valid within `reach`
    poly: tuple[float, ...]
    reach: tuple[float, float]
    # SpecKCast: mean power of the clean latents' DCT coefficients in each frequency band
    power: tuple[float, ...]
    # SpecKCast: how fast the forecast error of each band grows, in each quarter of the run
    drift: tuple[tuple[float, ...], ...] = ((1.0,) * 7,) * 4


_IDENTITY = Calibration((1.0, 0.0), (0.0, 1.0), (1.0,) * 7)
# By architecture, plus "_v" where the checkpoint predicts v: its outputs change differently
CALIBRATIONS: dict[str, Calibration] = {
    "sdxl": Calibration(
        (18.59, -28.85, 14.28, -1.918, 0.09472),
        (0.1274, 0.8072),
        (290.1, 35.07, 8.023, 1.863, 0.4665, 0.2049, 0.1803),
        (
            (407.3, 582.1, 1894.0, 7157.0, 14370.0, 10200.0, 4548.0),
            (5.214, 11.66, 43.82, 225.7, 767.8, 672.4, 284.3),
            (0.5986, 1.352, 2.663, 7.392, 23.95, 30.72, 21.93),
            (0.2007, 0.3628, 0.4362, 0.6664, 1.428, 2.392, 2.479),
        ),
    ),
    "anima": Calibration(
        (5737000.0, -353700.0, 7541.0, -61.21, 0.1995),
        (0.002957, 0.0277),
        (553.5, 18.0, 3.404, 0.7819, 0.1503, 0.02843, 0.01176),
        (
            (41.75, 1120.0, 4480.0, 12580.0, 64750.0, 763700.0, 3036000.0),
            (1.144, 19.47, 157.0, 1139.0, 6526.0, 43080.0, 176100.0),
            (1.691, 1.207, 5.071, 31.15, 245.3, 2114.0, 7951.0),
            (1.938, 0.2558, 0.2485, 0.4859, 2.277, 18.66, 63.46),
        ),
    ),
    "anima_3_8b": Calibration(
        (11950000.0, -1103000.0, 30850.0, -321.0, 1.161),
        (0.002009, 0.0198),
        (445.4, 36.55, 5.529, 1.142, 0.1974, 0.034, 0.01154),
        (
            (291.2, 1621.0, 13900.0, 45370.0, 1066000.0, 47070000.0, 472600000.0),
            (20.29, 185.2, 2465.0, 15300.0, 107300.0, 1282000.0, 11810000.0),
            (5.613, 4.974, 23.0, 171.7, 2167.0, 23010.0, 126700.0),
            (3.186, 0.5289, 0.2975, 0.4212, 2.086, 27.03, 178.9),
        ),
    ),
    "moss_image": Calibration(
        (-320.5, 178.6, -30.76, 3.157, 0.02055),
        (0.01775, 0.3015),
        (170.4, 54.08, 11.75, 4.154, 1.531, 0.5686, 0.3117),
        (
            (60.28, 333.9, 2801.0, 7726.0, 14770.0, 33710.0, 75870.0),
            (6.428, 15.31, 133.5, 702.1, 2725.0, 7894.0, 10370.0),
            (6.512, 5.121, 12.1, 34.97, 130.0, 504.3, 996.6),
            (4.94, 1.88, 1.321, 1.551, 2.897, 8.079, 16.8),
        ),
    ),
    "krea2": Calibration(
        (0.8035, -3.22, 4.561, -2.654, 0.6093),
        (0.5117, 1.467),
        (482.2, 29.04, 6.535, 1.173, 0.2279, 0.04011, 0.01451),
        (
            (121.6, 1211.0, 5766.0, 27810.0, 58230.0, 387500.0, 1365000.0),
            (3.437, 22.68, 137.4, 1281.0, 5934.0, 29910.0, 104000.0),
            (4.13, 2.449, 4.69, 25.56, 209.7, 1782.0, 4903.0),
            (6.872, 1.187, 0.7886, 1.15, 3.716, 24.83, 70.73),
        ),
    ),
}
CALIBRATIONS["sdxl_v"] = CALIBRATIONS["sdxl"]._replace(
    poly=(1413.0, -1836.0, 880.0, -183.2, 14.04), reach=(0.1851, 0.4307)
)


# --- forecast weights: a forecast is a weighted sum of the kept runs


def _differences(steps: Sequence[int], order: int) -> list[np.ndarray]:
    """Finite differences 0..order at the last of `steps`, each as weights of the values at `steps`."""
    rows = np.eye(len(steps))
    out = [rows[-1]]
    gaps = np.diff(steps)
    for i in range(min(order, len(steps) - 1)):
        rows = np.diff(rows, axis=0) / gaps[i:, None]
        out.append(rows[-1])
    return out


def taylor_weights(steps: Sequence[int], target: int, order: int) -> np.ndarray:
    """TaylorSeer (arXiv 2503.06923)."""
    k = target - steps[-1]
    return sum(d * k**i / math.factorial(i) for i, d in enumerate(_differences(steps, order)))


def hermite_weights(steps: Sequence[int], target: int, order: int, sigma: float) -> np.ndarray:
    """HiCache (arXiv 2508.16984): Taylor's monomials replaced by sigma^i * H_i(sigma * k)."""
    k = target - steps[-1]
    basis = lambda i: sigma**i * hermite.hermval(sigma * k, [0] * i + [1])
    return sum(d * basis(i) / math.factorial(i) for i, d in enumerate(_differences(steps, order)))


def spectral_weights(steps: Sequence[int], target: int, total: int, degree: int, ridge: float) -> np.ndarray:
    """Spectrum's ridge fit of Chebyshev polynomials over the run.

    Adapted from hanjq17/Spectrum (MIT, see THIRD_PARTY_NOTICES.md), whose penalty also shrinks the constant term and
    with it every forecast.
    """
    basis = lambda s: chebyshev.chebvander(2 * np.asarray(s, dtype=float) / max(total - 1, 1) - 1, degree)
    x = basis(steps)
    penalty = np.diag([0.0] + [ridge] * degree)
    return basis([target])[0] @ np.linalg.solve(x.T @ x + penalty, x.T)


def _last(steps: Sequence[int], _target: int) -> np.ndarray:
    return np.eye(len(steps))[-1]


def _combine(tensors: Sequence[torch.Tensor], weights: np.ndarray) -> torch.Tensor:
    used = [(t, float(w)) for t, w in zip(tensors, weights, strict=True) if w]
    if len(used) == 1 and used[0][1] == 1:
        return used[0][0]
    out = torch.zeros_like(tensors[0], dtype=torch.float32)
    for t, w in used:
        out.add_(t, alpha=w)
    return out


# --- gates: decide which steps run the whole denoiser


class _Gate:
    """`due` is asked once per step, `ran` told after each step that runs the whole denoiser."""

    def __init__(self) -> None:
        self.last = -1

    def due(self, step: int, x: torch.Tensor) -> bool:
        raise NotImplementedError

    def ran(self, step: int) -> None:
        self.last = step

    def output(self, out: torch.Tensor) -> None:
        """The guided output of a step that ran the whole denoiser."""


class _Interval(_Gate):
    def __init__(self, interval: float, growth: float = 0.0, warmup: int = 0) -> None:
        super().__init__()
        self.interval, self.growth, self.warmup = interval, growth, warmup

    def due(self, step: int, x: torch.Tensor) -> bool:
        return step - self.last >= math.floor(self.interval)

    def ran(self, step: int) -> None:
        super().ran(step)
        if step >= self.warmup:
            self.interval += self.growth


class _Threshold(_Gate):
    """Runs the denoiser once the change accumulated since its last run reaches the threshold."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold, self.total = threshold, 0.0

    def change(self, step: int, x: torch.Tensor) -> float:
        raise NotImplementedError

    def due(self, step: int, x: torch.Tensor) -> bool:
        self.total += self.change(step, x)
        return self.total >= self.threshold

    def ran(self, step: int) -> None:
        super().ran(step)
        self.total = 0.0


class _TimestepChange(_Threshold):
    """TeaCache (arXiv 2411.19108), with the timestep embedding as its input indicator."""

    def __init__(self, threshold: float, embeddings: torch.Tensor, calibration: Calibration) -> None:
        super().__init__(threshold)
        relative = relative_changes(embeddings)
        self.changes = [0.0, *np.polyval(calibration.poly, np.clip(relative, *calibration.reach)).clip(min=0).tolist()]

    def change(self, step: int, x: torch.Tensor) -> float:
        return self.changes[step]


def relative_changes(values: torch.Tensor) -> np.ndarray:
    """Relative L1 change of each row from the one before."""
    before, after = values[:-1].flatten(1), values[1:].flatten(1)
    return ((after - before).abs().mean(1) / before.abs().mean(1)).cpu().numpy()


class _FilteredChange(_Threshold):
    """SeaCache (arXiv 2602.18993): compares latents through the Wiener filter of a 1/f^beta image.

    Filters in the DCT basis where the paper uses the FFT, so image borders do not wrap around.
    """

    def __init__(self, threshold: float, beta: float, levels: list[tuple[float, float]], spatial: Callable) -> None:
        super().__init__(threshold)
        self.beta, self.levels, self.spatial = beta, levels, spatial
        self.previous: torch.Tensor | None = None

    def change(self, step: int, x: torch.Tensor) -> float:
        x = self.spatial(x).float()
        dct = _DCT.of(x)
        signal, noise = self.levels[step]
        signal = max(signal, 1e-6)
        gain = signal / (signal**2 + noise**2 * dct.frequency**self.beta)
        filtered = dct.inverse(dct.forward(x) * (gain / gain.mean()))
        previous, self.previous = self.previous, filtered
        if previous is None or previous.shape != filtered.shape:  # a guidance branch joined or left the batch
            return 0.0
        return ((filtered - previous).abs().mean() / previous.abs().mean()).item()


class _OutputChange(_Threshold):
    """EasyCache: predicts the output's change from the latents' and their ratio over the last two runs.

    Follows H-EmbodVis/EasyCache (Apache-2.0, see THIRD_PARTY_NOTICES.md).
    """

    def __init__(self, threshold: float) -> None:
        super().__init__(threshold)
        self.x: torch.Tensor | None = None
        self.at_run: tuple[torch.Tensor, torch.Tensor] | None = None  # latents and output
        self.scale: torch.Tensor | None = None  # relative output change per latent change

    def change(self, step: int, x: torch.Tensor) -> float:
        x = x.float()
        previous, self.x = self.x, x
        if previous is not None and previous.shape != x.shape:  # a guidance branch joined or left the batch
            self.at_run = self.scale = None
        if previous is None or self.scale is None:
            return math.inf
        return (self.scale * (x - previous).abs().mean()).item()

    def output(self, out: torch.Tensor) -> None:
        out = out.float()
        assert self.x is not None
        if self.at_run is not None:
            x, previous = self.at_run
            self.scale = (out - previous).abs().mean() / (self.x - x).abs().mean() / out.abs().mean()
        self.at_run = self.x, out


class _DCT:
    """Orthonormal 2D DCT-II of the last two dimensions, and each coefficient's frequency in cycles per pixel."""

    _cached: _DCT | None = None

    def __init__(self, height: int, width: int, device: torch.device) -> None:
        self.key = height, width, device
        self.h, self.w = self._basis(height).to(device), self._basis(width).to(device)
        fh, fw = torch.arange(height) / (2 * height), torch.arange(width) / (2 * width)
        self.frequency = (fh[:, None] ** 2 + fw**2).sqrt().to(device)

    @classmethod
    def of(cls, x: torch.Tensor) -> _DCT:
        key = x.shape[-2], x.shape[-1], x.device
        if cls._cached is None or cls._cached.key != key:
            cls._cached = cls(*key)
        return cls._cached

    @staticmethod
    def _basis(n: int) -> torch.Tensor:
        k = torch.arange(n, dtype=torch.float64)
        basis = torch.cos(math.pi / n * k[:, None] * (k + 0.5)) * math.sqrt(2 / n)
        basis[0] /= math.sqrt(2)
        return basis.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.h @ x @ self.w.T

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        return self.h.T @ z @ self.w


# --- SpecKCast (arXiv 2610.26837)

_BAND_EDGES = (1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2)


def frequency_bands(dct: _DCT) -> torch.Tensor:
    """The octave band of each coefficient, 0 the lowest; radius 1 is the corner of the spectrum."""
    radius = dct.frequency * math.sqrt(2)
    return torch.bucketize(radius, torch.tensor(_BAND_EDGES, device=radius.device), right=True)


class _SpectralForecast(_Gate):
    """Kalman forecast of the clean image's DCT coefficients, each band on the clock of its own emergence from noise.

    Written from the paper, with these differences: runs are taken as noise free, so the process noise cancels out of
    the gain; the bands' relative errors weigh by their power in the risk, whose root is compared to the threshold; and
    it forecasts the clean image, which unlike the output stays put under every prediction type.
    """

    def __init__(
        self, options: schemas.SpecKCastCache, levels: list[tuple[float, float]], calibration: Calibration
    ) -> None:
        super().__init__()
        self.options, self.power, self.drift = options, np.asarray(calibration.power), np.asarray(calibration.drift)
        log_snr = np.array([2 * math.log(max(a, 1e-6) / max(b, 1e-6)) for a, b in levels])
        gain = 1 / (1 + np.exp(-(log_snr[:, None] + np.log(self.power)) / options.temperature))
        clock = 2 * (gain - gain[0]) / np.maximum(gain[-1] - gain[0], 1e-9) - 1
        self.deltas = np.maximum(np.diff(clock, axis=0, prepend=clock[:1]), 1e-6)
        self.p = np.zeros((3, len(self.power)))  # covariance (11, 12, 22) of value and velocity
        self.risk_p = np.zeros_like(self.p)
        self.kappa = np.ones(len(self.power))  # how far the recent errors were from risk_p
        self.innovation: tuple[torch.Tensor, np.ndarray] | None = None
        self.step = 0
        self.mean: torch.Tensor | None = None
        self.velocity: torch.Tensor | None = None

    @staticmethod
    def _advance(
        p: np.ndarray, delta: np.ndarray, rho: np.ndarray | float, intensity: np.ndarray | float = 1.0
    ) -> np.ndarray:
        p11, p12, p22 = p
        return np.stack(
            [
                p11 + 2 * delta * p12 + delta**2 * p22 + intensity * delta**3 / 3,
                rho * (p12 + delta * p22) + intensity * delta**2 / 2,
                rho**2 * p22 + intensity * delta,
            ]
        )

    def due(self, step: int, x: torch.Tensor) -> bool:
        if self.innovation is not None:
            errors, expected = self.innovation
            # moved before the cast: Arc A-Series GPUs have no float64
            ratio = errors.cpu().double().numpy() / self.power / expected
            self.kappa = np.clip(0.8 * self.kappa + 0.2 * ratio, 0.1, 10)
            self.innovation = None
        self.step = step
        delta = self.deltas[step]
        self.p = self._advance(self.p, delta, np.exp(-delta / self.options.tau))
        self.risk_p = self._advance(self.risk_p, delta, 0.9, self.drift[step * len(self.drift) // len(self.deltas)])
        if self.mean is None:
            return True
        progress = step / max(len(self.deltas) - 1, 1)
        risk = math.exp(-self.options.risk_decay * progress) * float(self.share @ (self.kappa * self.risk_p[0]))
        return math.sqrt(risk) > self.options.threshold or step - self.last > self.options.max_skip

    def _advance_mean(self) -> None:
        assert self.mean is not None and self.velocity is not None
        delta = self.deltas[self.step]
        delta_map, rho_map = self._maps(delta, np.exp(-delta / self.options.tau))
        self.mean = self.mean + delta_map * self.velocity
        self.velocity = self.velocity * rho_map

    def forecast(self, advanced: bool) -> torch.Tensor:
        """The clean image at this step; `advanced` is False when a sampler evaluates the same step again."""
        if advanced:
            self._advance_mean()
        return self.dct.inverse(self.mean)

    def observe(self, clean: torch.Tensor, advanced: bool) -> None:
        self.dct = _DCT.of(clean)
        z = self.dct.forward(clean)
        if self.mean is None:
            self.bands = frequency_bands(self.dct)
            counts = torch.bincount(self.bands.flatten(), minlength=len(self.power)).cpu().double().numpy()
            self.share = counts * self.power / (counts @ self.power)
            self.mean, self.velocity = z, torch.zeros_like(z)
        elif advanced:
            self._advance_mean()
            error = z - self.mean
            (gain,) = self._maps(self.p[1] / self.p[0])
            self.velocity = self.velocity + gain * error
            self.mean = z
            power = error.square().mean(tuple(range(error.ndim - 2)))
            sums = torch.zeros(len(self.power), device=z.device).index_add_(0, self.bands.flatten(), power.flatten())
            counts = torch.zeros_like(sums).index_add_(0, self.bands.flatten(), torch.ones_like(power).flatten())
            self.innovation = sums / counts.clamp(min=1), self.risk_p[0].copy()
        else:
            self.mean = z
        for p in (self.p, self.risk_p):
            p[2] -= np.divide(p[1] ** 2, p[0], out=np.zeros_like(p[0]), where=p[0] > 0)
            p[:2] = 0

    def _maps(self, *rows: np.ndarray) -> torch.Tensor:
        """Per-band values as one map over the coefficients each."""
        assert self.mean is not None
        values = torch.tensor(np.stack(rows), dtype=torch.float32)
        device = self.mean.device
        return (values if device.type == "cpu" else to_device_unqueued(values, device))[:, self.bands]


# --- how each denoiser is cut open


class Tap:
    """Records what a denoiser's blocks add to their input, or adds a forecast of it when the blocks were left out."""

    def __init__(self, branch: int) -> None:
        self.branch = branch
        self.entered: list[torch.Tensor] = []
        self.recorded: list[torch.Tensor] = []
        self.forecast: list[torch.Tensor] = []
        self.handles: list[Any] = []

    def enter(self, _module: nn.Module, _args: Any, out: torch.Tensor) -> None:
        if not self.forecast:
            self.entered.append(out)

    def leave(self, _module: nn.Module, args: Any) -> Any:
        hidden = args[0]
        if self.forecast:
            return (hidden + self.forecast.pop(0).to(hidden), *args[1:])
        self.recorded.append(hidden - self.entered.pop(0).flatten(1, -2))
        return None

    def clear(self) -> None:
        self.entered.clear()
        self.recorded.clear()
        self.forecast.clear()


@dataclass(frozen=True)
class Seam:
    """What caching needs to know about a denoiser class."""

    # registers the hooks that fill Tap.recorded
    tap: Callable[[Any, Tap], list[Any]]
    # (denoiser, tap, *args, **kwargs) -> the output with `tap.forecast` in place of the blocks
    shallow: Callable[..., torch.Tensor]
    # the weights behind the timestep embedding, and the embedding they give for scheduler timesteps
    time_module: Callable[[Any], nn.Module]
    time_embedding: Callable[[Any, torch.Tensor], torch.Tensor]


def tap_between(embedder: str, head: str) -> Callable[[Any, Tap], list[Any]]:
    """Tap a transformer from the output of its image `embedder` to the input of its output `head`."""
    return lambda denoiser, tap: [
        getattr(denoiser, embedder).register_forward_hook(tap.enter),
        getattr(denoiser, head).register_forward_pre_hook(tap.leave),
    ]


@dataclass(frozen=True)
class Space:
    """How latents, clean images and denoiser outputs relate; the defaults are flow matching's."""

    # scheduler timestep -> weights of the clean image and the noise in what the denoiser sees
    levels: Callable[[float], tuple[float, float]] = lambda t: (1 - t / 1000, t / 1000)
    # latents and timestep given to scheduler.step -> what the denoiser saw
    scale: Callable[[torch.Tensor, Any], torch.Tensor] = lambda sample, _t: sample
    prediction: str = "flow"

    def _weights(self, t: float) -> tuple[float, float, float]:
        clean, noise = self.levels(t)
        return (
            (clean if self.prediction == "v_prediction" else 1),
            noise,
            (clean if self.prediction == "epsilon" else 1),
        )

    def clean(self, out: torch.Tensor, x: torch.Tensor, t: float) -> torch.Tensor:
        c_x, noise, c_0 = self._weights(t)
        return (c_x * x.float() - noise * out.float()) / c_0

    def output(self, clean: torch.Tensor, x: torch.Tensor, t: float) -> torch.Tensor:
        c_x, noise, c_0 = self._weights(t)
        return (c_x * x.float() - c_0 * clean) / noise


class Grid(NamedTuple):
    """Latents packed into tokens, as (B, height * width, 4 * C)."""

    height: int
    width: int

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_shuffle(x.transpose(1, 2).unflatten(2, (self.height, self.width)), 2)

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        return F.pixel_unshuffle(x, 2).flatten(2).transpose(1, 2)


class _Run:
    """One generation's cache: what replaces the denoiser's call, and what scheduler.step is told."""

    def __init__(
        self, options: Any, cache: DenoiserCache, tap: Tap | None, scheduler: Any, space: Space, grid: Grid | None
    ) -> None:
        self.options, self.cache, self.tap = options, cache, tap
        self.scheduler, self.space, self.grid = scheduler, space, grid
        self.whole = cache.denoiser._compiled_call_impl or cache.denoiser._call_impl
        self.steps: list[int] = []  # of each scheduler.step call; samplers may evaluate a timestep twice
        self.calls = 0  # scheduler.step calls so far
        self.branch = 0  # denoiser calls since the last one
        self.step = -1
        self.advanced = self.skipping = False
        self.signature: Any = None
        self.history: dict[int, dict[int, list[torch.Tensor]]] = {}  # by branch, then step
        self.whole_steps = self.total = 0

    def _start(self) -> None:
        self.timesteps = [float(t) for t in self.scheduler.timesteps.tolist()]
        changes = (a != b for a, b in itertools.pairwise(self.timesteps))
        self.steps = list(itertools.accumulate(changes, initial=0))
        self.total = self.steps[-1] + 1
        distinct = [t for t, _ in itertools.groupby(self.timesteps)]
        levels = [self.space.levels(t) for t in distinct]
        o = self.options
        key = self.cache.arch + ("_v" if self.space.prediction == "v_prediction" else "")
        calibration = self.cache.calibration or CALIBRATIONS.get(key, _IDENTITY)
        spatial = self.grid.unpack if self.grid else lambda x: x
        self.weights: Callable[[Sequence[int], int], np.ndarray] = _last
        self.keep = 1
        match o.method:
            case "taylorseer":
                self.gate: _Gate = _Interval(o.interval)
                self.weights, self.keep = partial(taylor_weights, order=o.order), o.order + 1
            case "hicache":
                self.gate = _Interval(o.interval)
                self.weights, self.keep = partial(hermite_weights, order=o.order, sigma=o.sigma), o.order + 1
            case "spectrum":
                self.gate = _Interval(o.window, o.flex, o.warmup)
                self.weights, self.keep = self._spectrum_weights, o.degree + 4
            case "teacache":
                embeddings = self.cache.time_embeddings(torch.tensor(distinct))
                self.gate = _TimestepChange(o.threshold, embeddings, calibration)
            case "seacache":
                self.gate = _FilteredChange(o.threshold, o.beta, levels, spatial)
                self.weights, self.keep = partial(taylor_weights, order=o.order), o.order + 1
            case "easycache":
                self.gate = _OutputChange(o.threshold)
            case "speckcast":
                self.gate = _SpectralForecast(o, levels, calibration)
            case "deepcache":
                self.gate = _Interval(o.interval)

    def _spectrum_weights(self, steps: Sequence[int], target: int) -> np.ndarray:
        o = self.options
        spectral = spectral_weights(steps, target, self.total, o.degree, o.ridge)
        return o.blend * spectral + (1 - o.blend) * taylor_weights(steps, target, 1)

    def _begin(self, x: torch.Tensor, signature: Any) -> None:
        if not self.steps:
            self._start()
        step = self.steps[self.calls]
        self.advanced = step != self.step
        if self.advanced:
            self.step = step
            due = self.gate.due(step, x)
            self.skipping = not (due or step < self.options.warmup or step >= self.total - self.options.tail)
        if signature != self.signature:  # e.g. a guidance branch joined or left
            self.signature = signature
            self.history.clear()
            self.skipping = False
        if not self.skipping and self.advanced:
            self.whole_steps += 1

    def denoise(self, *args: Any, **kwargs: Any) -> Any:
        x = args[0] if args else kwargs["hidden_states"]
        if self.branch == 0:
            self._begin(x, (x.shape, kwargs.get("sample_skip_layers")))
        branch = self.branch
        self.branch += 1
        if self.tap is None:
            return Transformer2DModelOutput(sample=x) if self.skipping else self.whole(*args, **kwargs)
        self.tap.clear()
        if self.skipping and (kept := self.history.get(branch)):
            weights = self.weights(list(kept), self.step)
            self.tap.forecast.extend(_combine(run, weights) for run in zip(*kept.values(), strict=True))
            return Transformer2DModelOutput(
                sample=self.cache.seam.shallow(self.cache.denoiser, self.tap, *args, **kwargs)
            )
        out = self.whole(*args, **kwargs)
        kept = self.history.setdefault(branch, {})
        kept[self.step] = list(self.tap.recorded)
        if len(kept) > self.keep:
            del kept[next(iter(kept))]
        self.tap.clear()
        return out

    def guided(self, out: torch.Tensor, t: Any, sample: torch.Tensor) -> torch.Tensor:
        """The output scheduler.step should get in place of `out`."""
        if isinstance(self.gate, _SpectralForecast):
            timestep = self.timesteps[self.calls]
            x = self.space.scale(sample, t)
            unpack, pack = (self.grid.unpack, self.grid.pack) if self.grid else (lambda v: v, lambda v: v)
            if self.skipping:
                clean = pack(self.gate.forecast(self.advanced))
                out = self.space.output(clean, x, timestep).to(out.dtype)
            else:
                self.gate.observe(unpack(self.space.clean(out, x, timestep)), self.advanced)
        elif not self.skipping and self.advanced:
            self.gate.output(out)
        if not self.skipping and self.advanced:
            self.gate.ran(self.step)
        self.calls += 1
        self.branch = 0
        if self.calls == len(self.steps):
            self.close()
        return out

    def close(self) -> None:
        """Free the kept features; the VAE decodes next."""
        self.history.clear()
        self.gate = _Gate()
        if self.tap is not None:
            self.tap.clear()


class DenoiserCache:
    """Caching for one loaded denoiser. Create it before offload hooks move the weights."""

    def __init__(self, denoiser: Any, seam: Seam, arch: schemas.ArchitectureId) -> None:
        self.denoiser, self.seam = denoiser, seam
        self.arch = arch
        self.time_module = copy.deepcopy(seam.time_module(denoiser)).cpu()
        # not float(): quantized layers need their FP8 tensors as they are, and hold the dtype they dequantize to
        self.time_module._apply(lambda t: t.float() if t.dtype in (torch.float16, torch.bfloat16) else t)
        for layer in self.time_module.modules():
            if isinstance(layer, QuantLinear):
                layer.dtype = torch.float32
        self.tap: Tap | None = None
        self.calibration: schemas.CacheCalibration | None = None  # the model's own; None uses the built-in one
        self.recorder: Any = None  # a calibration.Recorder while the model is being calibrated

    def time_embeddings(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.seam.time_embedding(self.time_module, timesteps.float())

    def prepare(self, options: Any) -> None:
        """Hook the denoiser for the method in `options`, or unhook it. The hooks stay between generations:
        torch.compile traces them into its graphs and, by default, does not notice later changes."""
        branch = None if options is None or options.method == "speckcast" else getattr(options, "branch", 0)
        if (self.tap.branch if self.tap else None) != branch:
            if self.tap is not None:
                for handle in self.tap.handles:
                    handle.remove()
            self.tap = None
            if branch is not None:
                self.tap = Tap(branch)
                self.tap.handles = self.seam.tap(self.denoiser, self.tap)
            if self.denoiser._compiled_call_impl is not None:
                torch.compiler.reset()


@contextmanager
def attach(
    cache: DenoiserCache | None, options: Any, scheduler: Any, *, space: Space | None = None, grid: Grid | None = None
) -> Generator[None]:
    """Cache the denoiser's calls inside the block, or nothing when `options` is None.

    Enter it last: `scheduler.step` must already carry every other wrapper, so that they see the forecast outputs.
    """
    if cache is not None:
        cache.prepare(options)
        if cache.recorder is not None:
            with cache.recorder.attach(cache, scheduler, space or Space(), grid):
                yield
            return
    if cache is None or options is None:
        yield
        return
    denoiser = cache.denoiser
    run = _Run(options, cache, cache.tap, scheduler, space or Space(), grid)
    compiled, step = denoiser._compiled_call_impl, scheduler.step

    @wraps(step)  # SDXL's pipeline inspects the signature
    def cached_step(out: torch.Tensor, t: Any, sample: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        return step(run.guided(out, t, sample), t, sample, *args, **kwargs)

    denoiser._compiled_call_impl = run.denoise  # what Module.__call__ prefers, outside every offload hook
    scheduler.step = cached_step
    try:
        yield
        log.info("%s ran the whole denoiser on %d of %d steps", options.method, run.whole_steps, run.total)
    finally:
        denoiser._compiled_call_impl = compiled
        scheduler.step = step
        run.close()
