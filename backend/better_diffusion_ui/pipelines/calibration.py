"""Fits the constants TeaCache and SpecKCast need from uncached generations of one model."""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from functools import wraps
from typing import Any, NamedTuple

import numpy as np
import torch

from .. import schemas
from . import cache

log = logging.getLogger(__name__)
_WARMUP = 3  # steps at the start whose changes are too large to be worth skipping
_BANDS = len(cache._IDENTITY.power)
_WINDOWS = len(cache._IDENTITY.drift)


class _Trajectory(NamedTuple):
    timestep_changes: np.ndarray
    output_changes: np.ndarray
    final_clean: torch.Tensor
    targets: torch.Tensor
    levels: list[tuple[float, float]]
    error_scale: np.ndarray | None


class Recorder:
    """Stands in for a cache: every step runs whole, and each generation leaves a trajectory."""

    def __init__(self) -> None:
        self.trajectories: list[_Trajectory] = []

    @contextmanager
    def attach(
        self, denoiser_cache: cache.DenoiserCache, scheduler: Any, space: cache.Space, grid: cache.Grid | None
    ) -> Generator[None]:
        step, spatial = scheduler.step, grid.unpack if grid else lambda x: x
        forecast_clean = cache.forecasts_clean(space, scheduler)
        changes: list[float] = []
        targets: list[torch.Tensor] = []
        last_clean: torch.Tensor | None = None
        previous: torch.Tensor | None = None

        @wraps(step)
        def recorded_step(out: torch.Tensor, t: Any, sample: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            nonlocal last_clean, previous
            clean = spatial(space.clean(out, space.scale(sample, t), float(t))).cpu()
            if not targets and len(cache.frequency_bands(cache._DCT.of(clean)).unique()) < _BANDS:
                raise ValueError("the image is too small to calibrate the cache; use a larger size")
            current = out.float()
            if previous is not None:
                changes.append(((current - previous).abs().mean() / previous.abs().mean()).item())
            previous = current
            last_clean = clean
            targets.append(clean if forecast_clean else spatial(current).cpu())
            return step(out, t, sample, *args, **kwargs)

        scheduler.step = recorded_step
        try:
            yield
        finally:
            scheduler.step = step
        assert last_clean is not None
        timesteps = scheduler.timesteps.float().cpu()
        levels = [space.levels(t) for t in timesteps.tolist()]
        self.trajectories.append(
            _Trajectory(
                cache.relative_changes(denoiser_cache.time_embeddings(timesteps)),
                np.array(changes),
                last_clean,
                torch.stack(targets),
                levels,
                cache.speckcast_error_scale(space, forecast_clean, levels),
            )
        )

    def fit(self) -> schemas.CacheCalibration:
        poly, reach = self._fit_teacache()
        power = self._fit_power()
        return schemas.CacheCalibration(
            steps=len(self.trajectories[0].targets),
            poly=poly.tolist(),
            reach=reach.tolist(),
            power=power.tolist(),
            drift=self._fit_drift(power).tolist(),
        )

    def _fit_teacache(self) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([t.timestep_changes[_WARMUP:] for t in self.trajectories])
        y = np.concatenate([t.output_changes[_WARMUP:] for t in self.trajectories])
        # every trajectory has the same timesteps, so only the steps of one tell the coefficients apart
        poly = np.polyfit(x, y, min(4, len(np.unique(x)) - 1))
        log.info("TeaCache mean fit error %.1f%%", 100 * np.abs(np.polyval(poly, x) - y).mean() / y.mean())
        return poly, np.array([x.min(), x.max()])

    def _fit_power(self) -> np.ndarray:
        dct = cache._DCT.of(self.trajectories[0].final_clean)
        bands = cache.frequency_bands(dct)
        power = torch.stack([dct.forward(t.final_clean).square().flatten(0, -3).mean(0) for t in self.trajectories])
        return np.array([power.mean(0)[bands == band].mean().item() for band in range(_BANDS)])

    def _fit_drift(self, power: np.ndarray) -> np.ndarray:
        """The forecasts' squared error over what SpecKCast expects of it with a drift of 1, at several intervals."""
        options = schemas.SpecKCastCache(method="speckcast")
        calibration = cache._IDENTITY._replace(power=power)
        ratios: list[list[np.ndarray]] = [[] for _ in range(_WINDOWS)]
        for trajectory in self.trajectories:
            steps = len(trajectory.targets)
            for interval in (2, 3, 4):
                for offset in range(interval):
                    gate = cache._SpectralForecast(options, trajectory.levels, calibration, trajectory.error_scale)
                    for step, value in enumerate(trajectory.targets):
                        gate.innovation = None
                        gate.due(step, value)
                        if step >= _WARMUP and (step - offset) % interval:
                            gate.forecast(True)
                            continue
                        gate.observe(value, True)
                        if step >= _WARMUP and gate.innovation is not None:
                            errors, expected = gate.innovation
                            ratios[step * _WINDOWS // steps].append(
                                errors.double().numpy() / power / np.maximum(expected, 1e-12)
                            )
        drift: list[np.ndarray] = []
        for window in reversed(ratios):  # a short run's first windows are all warm-up, so they take the next one's
            drift.append(np.mean(window, axis=0) if window else drift[-1])
        return np.array(drift[::-1])
