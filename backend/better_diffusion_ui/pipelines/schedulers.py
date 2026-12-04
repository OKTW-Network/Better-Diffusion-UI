"""ER-SDE (VP ER-SDE-Solver-3, arXiv 2309.06169) schedulers and flow-matching samplers on custom sigma grids."""

from __future__ import annotations

import inspect
import math
from typing import Any

import torch
from diffusers import (
    DEISMultistepScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    EulerDiscreteScheduler,
    FlowMatchEulerDiscreteScheduler,
    FlowMatchHeunDiscreteScheduler,
    FlowMatchLCMScheduler,
    LTXEulerAncestralRFScheduler,
    SASolverScheduler,
    UniPCMultistepScheduler,
)
from diffusers.schedulers.scheduling_utils import SchedulerOutput
from diffusers.utils.torch_utils import randn_tensor


_ER_INTEGRATION_POINTS = 200


def _er_noise_scaler(x: torch.Tensor) -> torch.Tensor:
    return x * ((x**0.3).exp() + 10.0)


class ERSDEMixin:
    """ER-SDE step for any scheduler that keeps per-step `sigmas`.

    Follows `vp_3_order_taylor` and `customized_func` (func_type=7) from QinpengCui/ER-SDE-Solver
    (MIT, Copyright (c) 2023 Qinpeng Cui; see THIRD_PARTY_NOTICES.md).
    Subclasses map sigmas to (alpha, lambda = sigma / alpha) and the model output to x0.
    """

    generator: torch.Generator | None = None

    def er_alphas_lambdas(self, sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def er_denoised(self, model_output: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor: ...

    # runs once per set_timesteps, from step() or scale_model_input(); set_timesteps is not overridden
    # because pipelines inspect its signature for `sigmas`
    def _init_step_index(self, timestep: Any) -> None:
        super()._init_step_index(timestep)  # type: ignore[misc]
        self._alphas, self._lambdas = self.er_alphas_lambdas(self.sigmas.double().cpu())  # type: ignore[attr-defined]
        self._old_x0: torch.Tensor | None = None
        self._old_d_x0: torch.Tensor | None = None

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Any,
        sample: torch.Tensor,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> Any:
        sched: Any = self
        if sched.step_index is None:
            sched._init_step_index(timestep)
        i = sched.step_index
        x = sample.float()
        x0 = self.er_denoised(model_output.float(), x, sched.sigmas[i].item())
        lambdas, alphas = self._lambdas, self._alphas
        if sched.sigmas[i + 1] == 0:
            x = x0
        else:
            fn_next = _er_noise_scaler(lambdas[i + 1])
            r_fn = (fn_next / _er_noise_scaler(lambdas[i])).item()
            r_alphas = (alphas[i + 1] / alphas[i]).item()
            alpha_next = alphas[i + 1].item()
            x = r_alphas * r_fn * x + alpha_next * (1 - r_fn) * x0
            if self._old_x0 is not None:
                width = lambdas[i] - lambdas[i + 1]
                points = torch.arange(_ER_INTEGRATION_POINTS, dtype=torch.float64) / _ER_INTEGRATION_POINTS
                lambda_indices = lambdas[i + 1] + points * width
                weights = width / _ER_INTEGRATION_POINTS / _er_noise_scaler(lambda_indices)
                s_int = weights.sum()
                d_x0 = (x0 - self._old_x0) / (lambdas[i] - lambdas[i - 1]).item()
                x = x + alpha_next * (lambdas[i + 1] - lambdas[i] + s_int * fn_next).item() * d_x0
                if self._old_d_x0 is not None:
                    s_d_int = ((lambda_indices - lambdas[i]) * weights).sum()
                    dd_x0 = 2 * (d_x0 - self._old_d_x0) / (lambdas[i] - lambdas[i - 2]).item()
                    x = x + alpha_next * ((lambdas[i + 1] - lambdas[i]) ** 2 / 2 + s_d_int * fn_next).item() * dd_x0
                self._old_d_x0 = d_x0
            noise = randn_tensor(x.shape, generator=generator or self.generator, device=x.device, dtype=x.dtype)
            x = x + alpha_next * (lambdas[i + 1] ** 2 - lambdas[i] ** 2 * r_fn**2).clamp(min=0).sqrt().item() * noise
        self._old_x0 = x0
        sched._step_index += 1
        x = x.to(model_output.dtype)
        return SchedulerOutput(prev_sample=x) if return_dict else (x,)


class FlowMatchERSDEScheduler(ERSDEMixin, FlowMatchEulerDiscreteScheduler):
    """ER-SDE for flow-matching models: x = (1 - sigma) * x0 + sigma * noise, model output = noise - x0."""

    def er_alphas_lambdas(self, sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # lambda = sigma / (1 - sigma) is infinite at sigma=1
        sigmas = sigmas.clamp(max=1 - 1e-4)
        return 1 - sigmas, sigmas / (1 - sigmas)

    def er_denoised(self, model_output: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor:
        return sample - sigma * model_output


class ERSDEScheduler(ERSDEMixin, EulerDiscreteScheduler):
    """ER-SDE on Euler's sigmas; latents are kept as x0 + sigma * noise, so alpha = 1 and lambda = sigma."""

    def er_alphas_lambdas(self, sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ones_like(sigmas), sigmas

    def er_denoised(self, model_output: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor:
        if self.config.prediction_type == "v_prediction":
            return model_output * (-sigma / (sigma**2 + 1) ** 0.5) + sample / (sigma**2 + 1)
        return sample - sigma * model_output


class FlowMatchRESMultistepScheduler(FlowMatchEulerDiscreteScheduler):
    """Second-order multistep RES (arXiv 2308.02157, Algorithm 4).

    With lambda = -log(sigma), flow latents follow dx/dlambda = -x + D(x), the semilinear ODE RES integrates.
    """

    def _init_step_index(self, timestep: Any) -> None:
        super()._init_step_index(timestep)
        self._prev_denoised: torch.Tensor | None = None

    def step(
        self, model_output: torch.Tensor, timestep: Any, sample: torch.Tensor, return_dict: bool = True, **_: Any
    ) -> Any:
        if self.step_index is None:
            self._init_step_index(timestep)
        n = self.step_index
        sigma, sigma_next = self.sigmas[n].item(), self.sigmas[n + 1].item()
        x = sample.float()
        denoised = x - sigma * model_output.float()
        if sigma_next == 0:
            # h is infinite: e^-h -> 0 and h * phi_1(-h) -> 1
            x = denoised
        else:
            lam = -math.log(sigma)
            h = -math.log(sigma_next) - lam
            phi_1 = math.expm1(-h) / -h
            if self._prev_denoised is None:
                # no D(x_{n-1}) yet: first-order exponential integrator
                x = math.exp(-h) * x + h * phi_1 * denoised
            else:
                c_2 = (-math.log(self.sigmas[n - 1].item()) - lam) / h
                phi_2 = (phi_1 - 1) / -h
                b_1, b_2 = phi_1 - phi_2 / c_2, phi_2 / c_2
                x = math.exp(-h) * x + h * (b_1 * denoised + b_2 * self._prev_denoised)
        self._prev_denoised = denoised
        self._step_index += 1
        x = x.to(model_output.dtype)
        return SchedulerOutput(prev_sample=x) if return_dict else (x,)


class GridSigmasMixin:
    """Runs a flow-matching scheduler on the sigmas (terminal 0 included) produced by a separate `grid` scheduler."""

    grid: Any
    generator: torch.Generator | None = None
    terminal_sigma = 0.0

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None, sigmas: Any = None, **_: Any
    ) -> None:
        if sigmas is None:
            self.grid.set_timesteps(num_inference_steps)
        else:
            self.grid.set_timesteps(sigmas=sigmas)
        # log(alpha) = log(1 - sigma) is -inf at sigma 1
        grid_sigmas = self.grid.sigmas.float().cpu().clamp(max=1 - 1e-6)
        grid_sigmas[-1] = self.terminal_sigma
        super().set_timesteps(len(grid_sigmas) - 1, device=device)  # type: ignore[misc]
        self.load_sigmas(grid_sigmas, device)

    def load_sigmas(self, sigmas: torch.Tensor, device: Any) -> None:
        self.sigmas = sigmas
        # float, not the int64 the multistep solvers round to: the transformers are conditioned on sigma * 1000
        self.timesteps = (sigmas[:-1] * self.config.num_train_timesteps).to(device)  # type: ignore[attr-defined]

    def step(self, model_output: Any, timestep: Any, sample: Any, **kwargs: Any) -> Any:
        # pipelines may not pass their generator to step()
        if kwargs.get("generator") is None and "generator" in inspect.signature(super().step).parameters:  # type: ignore[misc]
            kwargs["generator"] = self.generator
        return super().step(model_output, timestep, sample, **kwargs)  # type: ignore[misc]


class _GridHeunScheduler(GridSigmasMixin, FlowMatchHeunDiscreteScheduler):
    def load_sigmas(self, sigmas: torch.Tensor, device: Any) -> None:
        self.sigmas = torch.cat([sigmas[:1], sigmas[1:-1].repeat_interleave(2), sigmas[-1:]])
        self.timesteps = (self.sigmas[:-1] * self.config.num_train_timesteps).to(device)


class _GridEulerAncestralScheduler(GridSigmasMixin, LTXEulerAncestralRFScheduler):
    # step() indexes sigmas against the on-device sample
    def load_sigmas(self, sigmas: torch.Tensor, device: Any) -> None:
        super().load_sigmas(sigmas.to(device), device)


def _grid(cls: type) -> type:
    if cls is FlowMatchHeunDiscreteScheduler:
        return _GridHeunScheduler
    if cls is LTXEulerAncestralRFScheduler:
        return _GridEulerAncestralScheduler
    # DEIS and SA-Solver step in log(sigma), which is -inf at 0
    attrs = {"terminal_sigma": 1e-4} if cls in (DEISMultistepScheduler, SASolverScheduler) else {}
    return type(f"Grid{cls.__name__}", (GridSigmasMixin, cls), attrs)


_DPM = DPMSolverMultistepScheduler
# sampler -> (scheduler class, kwargs); names match models.FLOW_SAMPLERS
FLOW_SAMPLERS: dict[str, tuple[type, dict[str, Any]]] = {
    name: (_grid(cls), kwargs)
    for name, (cls, kwargs) in {
        "Euler": (FlowMatchEulerDiscreteScheduler, {}),
        "Euler a": (LTXEulerAncestralRFScheduler, {}),
        "Heun": (FlowMatchHeunDiscreteScheduler, {}),
        "DPM++ 2S": (DPMSolverSinglestepScheduler, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
        "DPM++ 2M": (_DPM, {"algorithm_type": "dpmsolver++", "solver_order": 2}),
        "DPM++ 2M SDE": (_DPM, {"algorithm_type": "sde-dpmsolver++", "solver_order": 2}),
        "DPM++ 2M SDE Heun": (_DPM, {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "solver_type": "heun"}),
        "DPM++ 3M SDE": (_DPM, {"algorithm_type": "sde-dpmsolver++", "solver_order": 3}),
        "DEIS": (DEISMultistepScheduler, {}),
        "SA-Solver": (SASolverScheduler, {}),
        "ER SDE": (FlowMatchERSDEScheduler, {}),
        "RES Multistep": (FlowMatchRESMultistepScheduler, {}),
        "UniPC": (UniPCMultistepScheduler, {}),
        "LCM": (FlowMatchLCMScheduler, {}),
    }.items()
}


def make_flow_scheduler(sampler: str, grid: Any, generator: torch.Generator | None = None) -> Any:
    """`generator` should be the pipeline's own: a fresh one with the same seed would re-add the initial noise."""
    cls, kwargs = FLOW_SAMPLERS[sampler]
    params = inspect.signature(cls.__init__).parameters
    flow = {k: v for k, v in {"prediction_type": "flow_prediction", "use_flow_sigmas": True}.items() if k in params}
    scheduler = cls(**flow, **kwargs)
    scheduler.grid = grid
    scheduler.generator = generator
    return scheduler
