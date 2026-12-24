"""ER-SDE (VP ER-SDE-Solver-3, arXiv 2309.06169) schedulers and flow-matching samplers on custom sigma grids."""

from __future__ import annotations

import inspect
import itertools
import math
from collections.abc import Callable
from typing import Any

import numpy as np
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

from .runtime import async_randn_tensor, to_device_unqueued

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
            if self._old_x0 is not None and (dl1 := (lambdas[i] - lambdas[i - 1]).item()) != 0:
                width = lambdas[i] - lambdas[i + 1]
                points = torch.arange(_ER_INTEGRATION_POINTS, dtype=torch.float64) / _ER_INTEGRATION_POINTS
                lambda_indices = lambdas[i + 1] + points * width
                weights = width / _ER_INTEGRATION_POINTS / _er_noise_scaler(lambda_indices)
                s_int = weights.sum()
                d_x0 = (x0 - self._old_x0) / dl1
                x = x + alpha_next * (lambdas[i + 1] - lambdas[i] + s_int * fn_next).item() * d_x0
                if self._old_d_x0 is not None and (dl2 := (lambdas[i] - lambdas[i - 2]).item()) != 0:
                    s_d_int = ((lambda_indices - lambdas[i]) * weights).sum()
                    dd_x0 = 2 * (d_x0 - self._old_d_x0) / dl2
                    x = x + alpha_next * ((lambdas[i + 1] - lambdas[i]) ** 2 / 2 + s_d_int * fn_next).item() * dd_x0
                self._old_d_x0 = d_x0
            noise = async_randn_tensor(x.shape, generator=generator or self.generator, device=x.device, dtype=x.dtype)
            x = x + alpha_next * (lambdas[i + 1] ** 2 - lambdas[i] ** 2 * r_fn**2).clamp(min=0).sqrt().item() * noise
        self._old_x0 = x0
        sched._step_index += 1
        x = x.to(model_output.dtype)
        return SchedulerOutput(prev_sample=x) if return_dict else (x,)


class FlowMatchERSDEScheduler(ERSDEMixin, FlowMatchEulerDiscreteScheduler):
    """ER-SDE for flow-matching models: x = (1 - sigma) * x0 + sigma * noise, model output = noise - x0."""

    def er_alphas_lambdas(self, sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # lambda = sigma / (1 - sigma) is infinite at sigma=1
        sigmas = sigmas.clamp(max=1 - 1e-6)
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


def _phis(h: float) -> tuple[float, float, float]:
    """phi_1..3(-h) by the recursion phi_{k+1}(z) = (phi_k(z) - 1/k!) / z (arXiv 2308.02157, Eq. 21)."""
    phi_1 = math.expm1(-h) / -h
    phi_2 = (phi_1 - 1) / -h
    return phi_1, phi_2, (phi_2 - 0.5) / -h


class RESMixin:
    """Refined Exponential Solver (arXiv 2308.02157) for any scheduler that keeps per-model-call `sigmas`.

    With lambda = -log(sigma), VE (x = x0 + sigma * noise) and flow (x = (1 - sigma) * x0 + sigma * noise) latents
    both follow dx/dlambda = -x + D(x), the semilinear ODE RES integrates, so the steps are shared.

    One stage (`c` = (0,)) is the multistep scheme (Algorithm 4; `history` 3 solves psi_1 = psi_2 = psi_3 = 0 of
    Eq. 47 for two past points), an SDE solver when `eta` > 0. More stages are the single-step Table 3 tableaux at
    nodes `c`; each step then costs that many model calls, except a step to sigma 0, which is x = D(x).
    """

    c: tuple[float, ...] = (0.0,)
    history = 2
    eta = 0.0
    generator: torch.Generator | None = None

    def res_denoised(self, model_output: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor: ...

    def to_ve(self, sigma: float) -> float:
        return sigma

    def res_layout(self, sigmas: torch.Tensor) -> torch.Tensor:
        """Step sigmas (terminal included) -> the sigma of every model call, plus the terminal one."""
        if len(self.c) == 1:
            return sigmas
        steps = sigmas.tolist()
        evals, self._plan = [], []
        for s, s_next in itertools.pairwise(steps):
            for i, c in enumerate(self.c if s_next else (0.0,)):
                evals.append(s * (s_next / s) ** c)
                self._plan.append((s, s_next, i))
        return torch.tensor(evals + steps[-1:], dtype=sigmas.dtype)

    def _init_step_index(self, timestep: Any) -> None:
        super()._init_step_index(timestep)  # type: ignore[misc]
        self._history: list[tuple[float, torch.Tensor]] = []
        self._stages: list[torch.Tensor] = []

    def _tableau(self, h: float) -> tuple[list[list[float]], list[float]]:
        """Table 3's RES rows: a_ij for stages 2.., then b_i."""
        phi_1, phi_2, _ = _phis(h)
        c2 = self.c[1]
        phi_12, phi_22, _ = _phis(c2 * h)
        if len(self.c) == 2:
            b2 = phi_2 / c2
            return [[c2 * phi_12]], [phi_1 - b2, b2]
        c3 = self.c[2]
        # Table 3 / Eq. 46 print c_3^3; psi_3 -> 0 as h -> 0 needs 2(gamma c2 + c3) = 3(gamma c2^2 + c3^2)
        gamma = (2 * c3 - 3 * c3**2) / (3 * c2**2 - 2 * c2)
        phi_13, phi_23, _ = _phis(c3 * h)
        a32 = gamma * c2 * phi_22 + c3**2 / c2 * phi_23
        b3 = phi_2 / (gamma * c2 + c3)
        return [[c2 * phi_12], [c3 * phi_13 - a32, a32]], [phi_1 - (gamma + 1) * b3, gamma * b3, b3]

    @staticmethod
    def _multistep_weights(h: float, cs: list[float]) -> list[float]:
        phi_1, phi_2, phi_3 = _phis(h)
        if not cs:
            return [phi_1]
        if len(cs) == 1:
            b2 = phi_2 / cs[0]
            return [phi_1 - b2, b2]
        c2, c3 = cs
        b2 = (2 * phi_3 - c3 * phi_2) / (c2 * (c2 - c3))
        b3 = (2 * phi_3 - c2 * phi_2) / (c3 * (c3 - c2))
        return [phi_1 - b2 - b3, b2, b3]

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Any,
        sample: torch.Tensor,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
        **_: Any,
    ) -> Any:
        sched: Any = self
        if sched.step_index is None:
            sched._init_step_index(timestep)
        k = sched.step_index
        x = sample.float()
        d = self.res_denoised(model_output.float(), x, sched.sigmas[k].item())
        if len(self.c) > 1:
            s, s_next, i = self._plan[k]
            if i == 0:
                self._x_n, self._stages = x, []
            self._stages.append(d)
            if s_next == 0:
                x = d
            else:
                h = math.log(s / s_next)
                a, b = self._tableau(h)
                weights, c = (b, 1.0) if i + 1 == len(self.c) else (a[i], self.c[i + 1])
                x = math.exp(-c * h) * self._x_n + h * sum(w * dj for w, dj in zip(weights, self._stages))
        else:
            sigma, sigma_next = sched.sigmas[k].item(), sched.sigmas[k + 1].item()
            if sigma_next == 0:
                x = d
            else:
                # the SDE works in VE coordinates y = x / alpha, where its noise is additive; with mu = (1 + eta)
                # lambda its drift is dy/dmu = -y + D (DPM-Solver++ SDE, arXiv 2211.01095), so RES steps (1 + eta) h
                # and the past nodes c keep their ratios
                u = self.to_ve if self.eta else (lambda s: s)
                h = math.log(u(sigma) / u(sigma_next))
                cs = [math.log(u(sigma) / u(s_prev)) / h for s_prev, _ in self._history]
                h_drift = (1 + self.eta) * h
                weights = self._multistep_weights(h_drift, cs)
                ds = [d, *(dj for _, dj in self._history)]
                y = math.exp(-h_drift) * x * u(sigma) / sigma + h_drift * sum(w * dj for w, dj in zip(weights, ds))
                if self.eta:
                    noise = async_randn_tensor(
                        x.shape, generator=generator or self.generator, device=x.device, dtype=x.dtype
                    )
                    y = y + u(sigma_next) * (-math.expm1(-2 * self.eta * h)) ** 0.5 * noise
                x = sigma_next / u(sigma_next) * y
            self._history = [(sigma, d), *self._history][: self.history - 1]
        sched._step_index += 1
        x = x.to(model_output.dtype)
        return SchedulerOutput(prev_sample=x) if return_dict else (x,)


class RESScheduler(RESMixin, EulerDiscreteScheduler):
    """RES on Euler's sigmas; latents are kept as x0 + sigma * noise."""

    res_denoised = ERSDEScheduler.er_denoised

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None, timesteps: Any = None, sigmas: Any = None
    ) -> None:
        super().set_timesteps(num_inference_steps, device=device, timesteps=timesteps, sigmas=sigmas)
        if len(self.c) > 1:
            log_sigmas = np.log((((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5).cpu().numpy())
            self.sigmas = self.res_layout(self.sigmas)
            t = [self._sigma_to_t(s, log_sigmas) for s in self.sigmas[:-1].numpy()]
            self.timesteps = torch.tensor(np.array(t), dtype=torch.float32, device=self.timesteps.device)


def res_schedulers(base: type) -> dict[str, type]:
    """Sampler name -> RES variant of `base`."""
    variants: dict[str, dict[str, Any]] = {
        "RES Multistep": {},
        "RES Multistep SDE": {"eta": 1.0},
        "RES 3M": {"history": 3},
        "RES 2S": {"c": (0.0, 0.5), "order": 2},
        # Kutta's nodes; c = (0, 1/3, 2/3) makes gamma 0, the degenerate tableau the paper contrasts with
        "RES 3S": {"c": (0.0, 0.5, 1.0), "order": 3},
    }
    return {name: type(name.replace(" ", "") + base.__name__, (base,), attrs) for name, attrs in variants.items()}


class DPMPP3MSDEScheduler(DPMSolverMultistepScheduler):
    """Fixes the third-order SDE step, whose D2 weight diffusers sets to alpha_t * (phi - 0.5) for the alpha_t * (phi +
    0.5) of k-diffusion's `sample_dpmpp_3m_sde` (MIT, see THIRD_PARTY_NOTICES.md): an O(1) error that grows with steps.
    """

    def multistep_dpm_solver_third_order_update(
        self, model_output_list: list[torch.Tensor], *args: Any, sample: Any = None, noise: Any = None, **kwargs: Any
    ) -> torch.Tensor:
        x_t = super().multistep_dpm_solver_third_order_update(
            model_output_list, *args, sample=sample, noise=noise, **kwargs
        )
        if self.config.algorithm_type != "sde-dpmsolver++":
            return x_t
        k = self.step_index
        alpha_t, _ = self._sigma_to_alpha_sigma_t(self.sigmas[k + 1])
        l2, l1, l0, lt = (torch.log(a / s) for a, s in map(self._sigma_to_alpha_sigma_t, self.sigmas[k - 2 : k + 2]))
        r0, r1 = (l0 - l1) / (lt - l0), (l1 - l2) / (lt - l0)
        m0, m1, m2 = model_output_list[-1], model_output_list[-2], model_output_list[-3]
        return x_t + alpha_t * ((m0 - m1) / r0 - (m1 - m2) / r1) / (r0 + r1)


class AsyncUniPCMultistepScheduler(UniPCMultistepScheduler):
    """UniPC without per-step host syncs: stages sigmas to GPU and calls `solve_ex` inside BH updates."""

    _sigmas_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def _run_bh(self, fn: Callable[..., torch.Tensor], device: torch.device, *args: Any, **kwargs: Any) -> torch.Tensor:
        if device.type not in ("cuda", "xpu"):
            return fn(*args, **kwargs)
        cpu_s = self.sigmas
        if (cache := self._sigmas_cache) is not None and cache[0] is cpu_s and cache[1].device == device:
            gpu_s = cache[1]
        else:
            gpu_s = to_device_unqueued(cpu_s, device)
            self._sigmas_cache = (cpu_s, gpu_s)
        orig_solve = torch.linalg.solve
        # Keep convert_model_output on CPU sigmas (preserves fp16 precision) and solve without host sync
        self.sigmas = gpu_s
        torch.linalg.solve = lambda a, b: torch.linalg.solve_ex(a, b)[0]
        try:
            return fn(*args, **kwargs)
        finally:
            torch.linalg.solve = orig_solve
            self.sigmas = cpu_s

    def multistep_uni_p_bh_update(self, model_output: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._run_bh(super().multistep_uni_p_bh_update, model_output.device, model_output, *args, **kwargs)

    def multistep_uni_c_bh_update(self, this_model_output: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self._run_bh(
            super().multistep_uni_c_bh_update, this_model_output.device, this_model_output, *args, **kwargs
        )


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
        # DEIS, UniPC, SA-Solver and DPM++ 2S otherwise step in the latents' dtype, which Krea2Pipeline keeps in half
        prev_sample = super().step(model_output, timestep, sample.float(), **kwargs)[0].to(sample.dtype)  # type: ignore[misc]
        return SchedulerOutput(prev_sample=prev_sample) if kwargs.get("return_dict", True) else (prev_sample,)


class _GridHeunScheduler(GridSigmasMixin, FlowMatchHeunDiscreteScheduler):
    def load_sigmas(self, sigmas: torch.Tensor, device: Any) -> None:
        self.sigmas = torch.cat([sigmas[:1], sigmas[1:-1].repeat_interleave(2), sigmas[-1:]])
        self.timesteps = (self.sigmas[:-1] * self.config.num_train_timesteps).to(device)


class _GridEulerAncestralScheduler(GridSigmasMixin, LTXEulerAncestralRFScheduler):
    # Keep sigmas on CPU so step() does not sync checking terminal sigma; 0-D CPU scalars broadcast without a copy.
    def _sigma_broadcast(self, sigma: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        return sigma.squeeze()


class FlowMatchRESScheduler(RESMixin, GridSigmasMixin, FlowMatchEulerDiscreteScheduler):
    res_denoised = FlowMatchERSDEScheduler.er_denoised

    def to_ve(self, sigma: float) -> float:
        return sigma / (1 - sigma)

    def load_sigmas(self, sigmas: torch.Tensor, device: Any) -> None:
        super().load_sigmas(self.res_layout(sigmas), device)


def _grid(cls: type) -> type:
    if issubclass(cls, GridSigmasMixin):
        return cls
    if cls is FlowMatchHeunDiscreteScheduler:
        return _GridHeunScheduler
    if cls is LTXEulerAncestralRFScheduler:
        return _GridEulerAncestralScheduler
    # DEIS and SA-Solver step in log(sigma), which is -inf at 0
    attrs = {"terminal_sigma": 1e-4} if cls in (DEISMultistepScheduler, SASolverScheduler) else {}
    return type(f"Grid{cls.__name__}", (GridSigmasMixin, cls), attrs)


_DPM = DPMSolverMultistepScheduler
# sampler -> (scheduler class, kwargs); names match architectures.FLOW_SAMPLERS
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
        "DPM++ 3M SDE": (DPMPP3MSDEScheduler, {"algorithm_type": "sde-dpmsolver++", "solver_order": 3}),
        "DEIS": (DEISMultistepScheduler, {}),
        "SA-Solver": (SASolverScheduler, {}),
        "ER SDE": (FlowMatchERSDEScheduler, {}),
        **{name: (cls, {}) for name, cls in res_schedulers(FlowMatchRESScheduler).items()},
        "UniPC": (AsyncUniPCMultistepScheduler, {}),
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


class LinspaceFlowGrid(FlowMatchEulerDiscreteScheduler):
    """Unshifted linspace(1, 1/N, N) shifted once, avoiding diffusers' double shift of sigma_min when sigmas is None."""

    def set_timesteps(self, num_inference_steps: int) -> None:
        super().set_timesteps(sigmas=np.linspace(1.0, 1 / num_inference_steps, num_inference_steps))


class ShiftedBetaGrid(FlowMatchEulerDiscreteScheduler):
    """Beta spacing (arXiv 2407.12173) over the full unshifted training range [1/T, 1], then shifted.

    diffusers' `use_beta_sigmas` re-spaces the already shifted sigmas between their endpoints, discarding the shift.
    Only the step count of passed sigmas is used: the paper rescales the steps to span the whole diffusion process.
    """

    def set_timesteps(self, num_inference_steps: int | None = None, device: Any = None, sigmas: Any = None, **kwargs):
        n = num_inference_steps if sigmas is None else len(sigmas)
        # drop the 1/T end, the sampler steps to 0 instead: the step into 1/T is ~2.5x as long in log sigma as the one
        # before it, which multistep solvers overshoot extrapolating across
        sigmas = self._convert_to_beta(np.array([1.0, 1 / self.config.num_train_timesteps]), n + 1)[:-1]
        super().set_timesteps(device=device, sigmas=sigmas, **kwargs)


def make_shifted_flow_scheduler(
    sampler: str, schedule: str, shift: float, generator: torch.Generator | None = None
) -> Any:
    """A FLOW_SAMPLERS sampler on a static-shift grid spaced by `schedule`: Simple, Karras, Exponential or Beta."""
    grid = (ShiftedBetaGrid if schedule == "Beta" else FlowMatchEulerDiscreteScheduler)(
        shift=shift,
        use_karras_sigmas=schedule == "Karras",
        use_exponential_sigmas=schedule == "Exponential",
    )
    return make_flow_scheduler(sampler, grid, generator)
