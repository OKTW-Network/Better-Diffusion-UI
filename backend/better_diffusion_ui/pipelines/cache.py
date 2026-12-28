"""Denoiser caches: run the whole denoiser on some steps only and forecast the rest from what those runs produced.

Feature caches keep what the denoiser's blocks add to their input; a skipped step still runs the input and output
layers on the current latents and timestep. SpecKCast instead forecasts the guided denoiser output (or clean image for
v-prediction and stochastic samplers) and runs nothing.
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
            (7.106, 43.21, 228.2, 872.4, 1775.0, 1087.0, 410.9),
            (1.543, 4.903, 17.83, 74.7, 214.9, 174.8, 82.39),
            (0.4115, 0.8677, 1.687, 4.236, 12.34, 16.55, 13.48),
            (0.09814, 0.1965, 0.2593, 0.4188, 0.9166, 1.678, 1.87),
        ),
    ),
    "anima": Calibration(
        (5772000.0, -355600.0, 7575.0, -61.25, 0.2007),
        (0.002956, 0.0277),
        (540.7, 18.68, 3.562, 0.7595, 0.1807, 0.0349, 0.01259),
        (
            (3.919, 258.5, 1170.0, 6792.0, 12580.0, 46550.0, 182400.0),
            (1.885, 20.97, 160.8, 941.5, 2737.0, 10840.0, 35860.0),
            (2.952, 2.403, 8.338, 46.32, 202.3, 1021.0, 3229.0),
            (16.29, 2.241, 1.917, 3.041, 8.037, 39.51, 119.6),
        ),
    ),
    "anima_3_8b": Calibration(
        (23200000.0, -1572000.0, 36770.0, -340.2, 1.121),
        (0.002009, 0.0198),
        (577.8, 38.08, 6.244, 1.203, 0.1951, 0.03145, 0.01007),
        (
            (116.4, 957.4, 11090.0, 73220.0, 495600.0, 3346000.0, 16340000.0),
            (15.67, 151.0, 1542.0, 9627.0, 70590.0, 461300.0, 1575000.0),
            (8.32, 6.782, 21.44, 128.8, 1056.0, 7737.0, 33050.0),
            (651.9, 36.34, 13.05, 8.792, 12.28, 59.77, 257.4),
        ),
    ),
    "moss_image": Calibration(
        (-212.1, 120.7, -20.58, 2.511, 0.02009),
        (0.01775, 0.3015),
        (444.2, 41.81, 14.29, 4.446, 1.316, 0.3609, 0.1617),
        (
            (16.14, 362.3, 1013.0, 2723.0, 7401.0, 16920.0, 37600.0),
            (9.653, 44.82, 133.3, 467.5, 1559.0, 4491.0, 7695.0),
            (17.15, 14.41, 21.82, 53.4, 174.2, 572.6, 1129.0),
            (67.42, 11.99, 8.109, 7.779, 11.97, 31.24, 70.45),
        ),
    ),
    "krea2": Calibration(
        (0.9289, -3.717, 5.268, -3.082, 0.6953),
        (0.5117, 1.467),
        (517.0, 26.63, 6.144, 1.095, 0.2129, 0.03528, 0.01132),
        (
            (11.16, 212.8, 1313.0, 4647.0, 14650.0, 58290.0, 163800.0),
            (2.975, 18.07, 90.98, 637.0, 2910.0, 12060.0, 35260.0),
            (6.96, 5.462, 9.257, 42.61, 251.6, 1469.0, 3961.0),
            (33.17, 7.215, 4.993, 5.751, 13.62, 68.12, 195.7),
        ),
    ),
    "z_image": Calibration(
        (11810.0, -3395.0, 12.61, 64.93, -4.445),
        (0.1187, 0.1823),
        (1111.0, 44.02, 12.25, 2.661, 0.571, 0.1788, 0.1069),
        (
            (3.75, 532.9, 1391.0, 6091.0, 23250.0, 76860.0, 197400.0),
            (4.759, 70.49, 329.4, 1552.0, 5126.0, 9055.0, 14740.0),
            (6.712, 12.17, 29.71, 135.1, 514.3, 852.2, 733.5),
            (9.681, 2.844, 2.905, 5.426, 17.46, 37.33, 38.86),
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

    Adapted from hanjq17/Spectrum (MIT, see THIRD_PARTY_NOTICES.md), whose uniform penalty also shrinks T0 and T1 and
    pulls forecasts backward toward the window mean. Both stay unpenalized, while k >= 2 scale by (k - 1)^4 to damp
    edge oscillation.
    """
    if len(steps) < 2:
        return np.ones(len(steps))
    basis = lambda s: chebyshev.chebvander(2 * np.asarray(s, dtype=float) / max(total - 1, 1) - 1, degree)
    x = basis(steps)
    penalty = np.diag([0.0, 0.0] + [ridge * (k - 1) ** 4 for k in range(2, degree + 1)])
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
# Observation noise and initial velocity variance (normalized by q) for the mean Kalman filter.
_OBS_NOISE = 1e-4
_INIT_VEL_VAR = 1.0


def frequency_bands(dct: _DCT) -> torch.Tensor:
    """The octave band of each coefficient, 0 the lowest; radius 1 is the corner of the spectrum."""
    radius = dct.frequency * math.sqrt(2)
    return torch.bucketize(radius, torch.tensor(_BAND_EDGES, device=radius.device), right=True)


def _is_stochastic(scheduler: Any) -> bool:
    """True for SDE / ancestral samplers whose added noise makes raw denoiser outputs jump between steps."""
    config = getattr(scheduler, "config", None)
    if getattr(config, "algorithm_type", "") == "sde-dpmsolver++":
        return True
    return any(tag in type(scheduler).__name__ for tag in ("Ancestral", "SDE", "DDPM", "LCM", "TCD", "SASolver"))


def forecasts_clean(space: Space, scheduler: Any) -> bool:
    """Whether SpecKCast should forecast x0 instead of the raw guided output.

    ODE flow-matching and epsilon models forecast the guided output directly as in the paper; v-prediction rotates with
    (alpha, sigma) and stochastic samplers inject fresh noise every step, so both forecast the clean image instead.
    """
    return space.prediction == "v_prediction" or _is_stochastic(scheduler)


def speckcast_error_scale(
    space: Space, forecast_clean: bool, levels: Sequence[tuple[float, float]]
) -> np.ndarray | None:
    """Scale squared forecast error into the risk units used by drift (clean x0 for SDXL, output v for flow)."""
    if space.prediction == "epsilon" and not forecast_clean:
        return np.array([(max(b, 1e-6) / max(a, 1e-6)) ** 2 for a, b in levels])
    if space.prediction == "flow" and forecast_clean:
        return np.array([(1.0 / max(b, 1e-6)) ** 2 for _, b in levels])
    return None


class _SpectralForecast(_Gate):
    """Kalman forecast of the denoiser output's DCT coefficients, each band on its own noise-emergence clock.

    Follows arXiv 2610.26837: each band tracks value and damped velocity in warped log-SNR time with observation noise
    and online-adapted process intensity, while a decoupled sidecar covariance estimates per-band relative error risk.
    Without LPIPS perturbation weights, bands are weighed by their calibrated signal share and compared as root-risk.
    """

    def __init__(
        self,
        options: schemas.SpecKCastCache,
        levels: list[tuple[float, float]],
        calibration: Calibration,
        error_scale: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.options, self.power, self.drift = options, np.asarray(calibration.power), np.asarray(calibration.drift)
        self.error_scale = np.ones(len(levels)) if error_scale is None else error_scale
        log_snr = np.array([2 * math.log(max(a, 1e-6) / max(b, 1e-6)) for a, b in levels])
        gain = 1 / (1 + np.exp(-(log_snr[:, None] + np.log(self.power)) / options.temperature))
        clock = 2 * (gain - gain[0]) / np.maximum(gain[-1] - gain[0], 1e-9) - 1
        self.deltas = np.maximum(np.diff(clock, axis=0, prepend=clock[:1]), 1e-6)
        self.p = np.zeros((3, len(self.power)))  # covariance (11, 12, 22) of value and velocity
        self.risk_p = np.zeros_like(self.p)
        self.kappa = np.ones(len(self.power))  # how far the recent errors were from risk_p
        self.innovation: tuple[torch.Tensor, np.ndarray] | None = None
        self.step = 0
        self.window = 0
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
            ratio = errors.cpu().double().numpy() / self.power / np.maximum(expected, 1e-12)
            self.kappa = np.clip(0.8 * self.kappa + 0.2 * ratio, 0.1, 10)
            self.innovation = None
        self.step = step
        delta = self.deltas[step]
        window = step * len(self.drift) // len(self.deltas)
        if window != self.window:
            # cap carried-over velocity variance into quieter quarters while preserving accumulated risk_p[0]
            scale = np.minimum(self.drift[window] / np.maximum(self.drift[self.window], 1e-12), 1.0)
            self.risk_p[1] *= np.sqrt(scale)
            self.risk_p[2] *= scale
            self.window = window
        self.p = self._advance(self.p, delta, np.exp(-delta / self.options.tau), self.kappa)
        self.risk_p = self._advance(self.risk_p, delta, 0.9, self.drift[window])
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
        """The target tensor at this step; `advanced` is False when a sampler evaluates the same step again."""
        if advanced:
            self._advance_mean()
        return self.dct.inverse(self.mean)

    def observe(self, target: torch.Tensor, advanced: bool) -> None:
        self.dct = _DCT.of(target)
        z = self.dct.forward(target)
        if self.mean is None:
            self.bands = frequency_bands(self.dct)
            counts = torch.bincount(self.bands.flatten(), minlength=len(self.power)).cpu().double().numpy()
            self.share = counts * self.power / (counts @ self.power)
            self.mean, self.velocity = z, torch.zeros_like(z)
            self.p[:] = 0
            self.p[2] = _INIT_VEL_VAR
            self.risk_p[:] = 0
            self.last = self.step
            return
        if advanced:
            self._advance_mean()
            error = z - self.mean
            # anchor value to the exact denoiser output so stale early predictions cannot ghost into skips;
            # regularize only the velocity gain so tiny early high-frequency deltas do not amplify jitter
            k1 = self.p[1] / (self.p[0] + _OBS_NOISE)
            (k1_map,) = self._maps(k1)
            self.velocity = self.velocity + k1_map * error
            self.mean = z
            self.p[2] = np.maximum(self.p[2] - k1 * self.p[1], 0.0)
            self.p[:2] = 0
            # only adapt kappa after a skipped step, matching calibration (also skips step 1 since last == 0)
            if self.step - self.last > 1:
                power = error.square().mean(tuple(range(error.ndim - 2)))
                sums = torch.zeros(len(self.power), device=z.device).index_add_(
                    0, self.bands.flatten(), power.flatten()
                )
                counts = torch.zeros_like(sums).index_add_(0, self.bands.flatten(), torch.ones_like(power).flatten())
                self.innovation = (
                    sums / counts.clamp(min=1) * float(self.error_scale[self.step]),
                    self.risk_p[0].copy(),
                )
            self.risk_p[2] -= np.divide(
                self.risk_p[1] ** 2, self.risk_p[0], out=np.zeros_like(self.risk_p[0]), where=self.risk_p[0] > 0
            )
            self.risk_p[:2] = 0
            self.last = self.step
        else:
            self.mean = z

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
            return (hidden + self.forecast.pop(0)[:, : hidden.shape[1]].to(hidden), *args[1:])
        entered = self.entered.pop(0).reshape(len(hidden), -1, hidden.shape[-1])
        self.recorded.append(hidden[:, : entered.shape[1]] - entered)  # Z-Image's text tokens follow the image's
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
        denoiser.get_submodule(embedder).register_forward_hook(tap.enter),
        denoiser.get_submodule(head).register_forward_pre_hook(tap.leave),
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
    """Latents patchified 2x2 into channels: 3D tokens (B, height * width, 4 * C) or 4D (B, 4 * C, H, W)."""

    height: int = 0
    width: int = 0

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.transpose(1, 2).unflatten(2, (self.height, self.width))
        return F.pixel_shuffle(x, 2)

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pixel_unshuffle(x, 2)
        return x.flatten(2).transpose(1, 2) if self.height else x


class _Run:
    """One generation's cache: what replaces the denoiser's call, and what scheduler.step is told."""

    def __init__(
        self, options: Any, cache: DenoiserCache, tap: Tap | None, scheduler: Any, space: Space, grid: Grid | None
    ) -> None:
        self.options, self.cache, self.tap = options, cache, tap
        self.scheduler, self.space, self.grid = scheduler, space, grid
        self.forecast_clean = forecasts_clean(space, scheduler)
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
                error_scale = speckcast_error_scale(self.space, self.forecast_clean, levels)
                self.gate = _SpectralForecast(o, levels, calibration, error_scale)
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
        if isinstance(x, list):
            x = torch.stack(x)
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
            unpack, pack = (self.grid.unpack, self.grid.pack) if self.grid else (lambda v: v, lambda v: v)
            if self.forecast_clean:
                timestep = self.timesteps[self.calls]
                x = self.space.scale(sample, t)
                if self.skipping:
                    clean = pack(self.gate.forecast(self.advanced))
                    out = self.space.output(clean, x, timestep).to(out.dtype)
                else:
                    self.gate.observe(unpack(self.space.clean(out, x, timestep)), self.advanced)
            elif self.skipping:
                out = pack(self.gate.forecast(self.advanced)).to(out.dtype)
            else:
                self.gate.observe(unpack(out.float()), self.advanced)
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
