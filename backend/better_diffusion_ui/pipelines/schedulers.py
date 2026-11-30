"""ER-SDE (VP ER-SDE-Solver-3, arXiv 2309.06169) schedulers."""

from __future__ import annotations

from typing import Any

import torch
from diffusers import EulerDiscreteScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_utils import SchedulerOutput
from diffusers.utils.torch_utils import randn_tensor


def _er_noise_scaler(x: torch.Tensor) -> torch.Tensor:
    return x * ((x**0.3).exp() + 10.0)


class ERSDEMixin:
    """ER-SDE step for any scheduler that keeps per-step `sigmas`.

    Subclasses map sigmas to (alpha, lambda = sigma / alpha) and the model output to the denoised sample.
    """

    generator: torch.Generator | None = None

    def er_alphas_lambdas(self, sigmas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def er_denoised(self, model_output: torch.Tensor, sample: torch.Tensor, sigma: float) -> torch.Tensor: ...

    # runs once per set_timesteps, from step() or scale_model_input(); set_timesteps is not overridden
    # because pipelines inspect its signature for `sigmas`
    def _init_step_index(self, timestep: Any) -> None:
        super()._init_step_index(timestep)  # type: ignore[misc]
        self._alphas, self._lambdas = self.er_alphas_lambdas(self.sigmas.double().cpu())  # type: ignore[attr-defined]
        self._old_denoised: torch.Tensor | None = None
        self._old_denoised_d: torch.Tensor | None = None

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
        denoised = self.er_denoised(model_output.float(), x, sched.sigmas[i].item())
        if sched.sigmas[i + 1] == 0:
            x = denoised
        else:
            lam = self._lambdas
            lam_s, lam_t = lam[i], lam[i + 1]
            alpha_t = self._alphas[i + 1].item()
            r = (_er_noise_scaler(lam_t) / _er_noise_scaler(lam_s)).item()
            x = (alpha_t / self._alphas[i].item()) * r * x + alpha_t * (1 - r) * denoised
            stage = min(3, i + 1)
            if stage >= 2:
                n = 200
                dt = lam_t - lam_s
                h = -dt / n
                pos = lam_t + torch.arange(n, dtype=torch.float64) * h
                scaled = _er_noise_scaler(pos)
                s = (1 / scaled).sum() * h
                denoised_d = (denoised - self._old_denoised) / (lam_s - lam[i - 1]).item()
                x = x + alpha_t * (dt + s * _er_noise_scaler(lam_t)).item() * denoised_d
                if stage >= 3:
                    s_u = ((pos - lam_s) / scaled).sum() * h
                    denoised_u = (denoised_d - self._old_denoised_d) / ((lam_s - lam[i - 2]) / 2).item()
                    x = x + alpha_t * (dt**2 / 2 + s_u * _er_noise_scaler(lam_t)).item() * denoised_u
                self._old_denoised_d = denoised_d
            noise = randn_tensor(x.shape, generator=generator or self.generator, device=x.device, dtype=x.dtype)
            x = x + alpha_t * (lam_t**2 - lam_s**2 * r**2).clamp(min=0).sqrt().item() * noise
        self._old_denoised = denoised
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
