"""Anima state-dict adapters, component loader, offload handling, and runner."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
from accelerate import cpu_offload, cpu_offload_with_hook
from diffusers import CosmosTransformer3DModel
from diffusers.guiders import ClassifierFreeGuidance
from diffusers.loaders.single_file_utils import convert_cosmos_transformer_checkpoint_to_diffusers
from diffusers.models import AnimaTextConditioner, embeddings
from diffusers.models.transformers.transformer_cosmos import CosmosAdaLayerNormZero, CosmosAttnProcessor2_0
from diffusers.modular_pipelines import PipelineState
from diffusers.modular_pipelines.anima import AnimaAutoBlocks
from diffusers.modular_pipelines.anima.before_denoise import AnimaTextConditioningStep
from diffusers.modular_pipelines.anima.encoders import AnimaTextEncoderStep
from PIL import Image
from transformers import Qwen3Config, Qwen3Model, T5TokenizerFast

from .. import architectures, kitchen, prompt_syntax, schemas
from ..models import GenerateParams
from . import cache, loading, lora, runtime
from . import offload as offload_mod
from .schedulers import make_shifted_flow_scheduler

_OFFLOAD_ORDER = ("text_encoder", "text_conditioner", "transformer", "vae")
CHECKPOINT_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")
_MAX_SEQUENCE_LENGTH = 512  # the pipeline's default T5 truncation

# Non-default values from circlestone-labs/Anima-Base-v1.0-Diffusers config.json files; its VAE uses all defaults
TRANSFORMER_CONFIG = {"num_attention_heads": 16, "rope_scale": (1.0, 4.0, 4.0), "extra_pos_embed_type": None}
_TEXT_ENCODER_CONFIG = {
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
}

_orig_apply_rotary_emb = embeddings.apply_rotary_emb


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: Any, **kwargs: Any) -> torch.Tensor:
    """diffusers' rotary embedding, without torch.cat for CosmosTransformer3DModel's calls on XPU.

    shortcut: torch.cat holds untracked driver memory on XPU until it has run, over 10 GB with a whole step queued;
    drop once PyTorch fixes it.
    """
    if x.device.type != "xpu" or kwargs != {"use_real": True, "use_real_unbind_dim": -2}:
        return _orig_apply_rotary_emb(x, freqs_cis, **kwargs)
    cos, sin = (freqs[None, None].to(x.device) for freqs in freqs_cis)
    real, imag = x.chunk(2, dim=-1)
    rotated = torch.empty_like(x)
    rotated[..., : real.shape[-1]].copy_(-imag)
    rotated[..., real.shape[-1] :].copy_(real)
    return (x.float() * cos + rotated.float() * sin).to(x.dtype)


embeddings.apply_rotary_emb = _apply_rotary_emb  # CosmosTransformer3DModel imports it on every attention call

_orig_cosmos_attention = CosmosAttnProcessor2_0.__call__


def _cosmos_attention(
    self: CosmosAttnProcessor2_0,
    attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    image_rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """diffusers' attention, with the QK norm and rotary embedding of self-attention in one kernel where it exists."""
    if encoder_hidden_states is not None or image_rotary_emb is None:
        return _orig_cosmos_attention(
            self, attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb
        )
    q, k, v = (
        proj(hidden_states).unflatten(2, (attn.heads, -1)).transpose(1, 2) for proj in (attn.to_q, attn.to_k, attn.to_v)
    )
    op = "rms_rope_split_half"
    if kitchen.accelerates(op, q.device):
        cos, sin = (freqs.chunk(2, dim=-1)[0] for freqs in image_rotary_emb)
        q, k = kitchen.rms_rope(q, k, cos, sin, attn.norm_q.weight, attn.norm_k.weight, attn.norm_q.eps, op)
    else:
        # separate steps, so each frees its input before the next runs
        q = attn.norm_q(q)
        k = attn.norm_k(k)
        q = _apply_rotary_emb(q, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
        k = _apply_rotary_emb(k, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
    out = kitchen.attention(q, k, v, attention_mask)
    return attn.to_out[0](out.transpose(1, 2).flatten(2))


CosmosAttnProcessor2_0.__call__ = _cosmos_attention

_orig_cosmos_adaln = CosmosAdaLayerNormZero.forward


def _cosmos_adaln(
    self: CosmosAdaLayerNormZero,
    hidden_states: torch.Tensor,
    embedded_timestep: torch.Tensor,
    temb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """diffusers' AdaLN, with the norm and its modulation in one kernel where it exists."""
    if not kitchen.accelerates("adaln", hidden_states.device):
        return _orig_cosmos_adaln(self, hidden_states, embedded_timestep, temb)
    modulation = self.linear_2(self.linear_1(self.activation(embedded_timestep)))
    if temb is not None:
        modulation = modulation + temb
    if modulation.ndim == 2:
        modulation = modulation.unsqueeze(1)
    shift, scale, gate = modulation.chunk(3, dim=-1)
    return kitchen.adaln(hidden_states, scale, shift, self.norm.eps), gate


CosmosAdaLayerNormZero.forward = _cosmos_adaln


def split_diffusion_state_dict(
    raw_sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split an Anima diffusion checkpoint into (CosmosTransformer3DModel, AnimaTextConditioner) state dicts."""
    transformer_sd: dict[str, torch.Tensor] = {}
    conditioner_sd: dict[str, torch.Tensor] = {}

    for raw_key, tensor in raw_sd.items():
        key = loading.strip_any_prefix(raw_key, CHECKPOINT_PREFIXES)
        if key.startswith("llm_adapter."):
            conditioner_sd[key.removeprefix("llm_adapter.")] = tensor
        elif key.startswith("text_conditioner."):
            conditioner_sd[key.removeprefix("text_conditioner.")] = tensor
        else:
            transformer_sd[key] = tensor

    if not conditioner_sd:
        raise ValueError("Anima diffusion safetensors is missing llm_adapter / text_conditioner weights")

    if "transformer_blocks.0.attn1.to_q.weight" not in transformer_sd:
        transformer_sd = convert_cosmos_transformer_checkpoint_to_diffusers(transformer_sd)

    return transformer_sd, conditioner_sd


def num_transformer_blocks(transformer_sd: dict[str, torch.Tensor]) -> int:
    """Block count of a converted transformer state dict (2B checkpoints have 28, 2.9B have 40)."""
    return 1 + max(int(k.split(".")[1]) for k in transformer_sd if k.startswith("transformer_blocks."))


def adapt_qwen3_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Normalize a Qwen3 text encoder safetensors dict for transformers.Qwen3Model."""
    adapted: dict[str, torch.Tensor] = {}
    for raw_key, tensor in raw_sd.items():
        key = loading.strip_any_prefix(raw_key, ("model.",))
        if key.startswith("lm_head."):
            continue
        adapted[key] = tensor
    return adapted


def adapt_lora_state_dict(sd: dict[str, torch.Tensor], module_paths: list[str]) -> dict[str, torch.Tensor]:
    """Kohya / dotted-key LoRAs to the `diffusion_model.*.lora_A/B` keys diffusers' Anima loader converts."""
    if any(k.startswith(("transformer.", "text_conditioner.")) for k in sd):
        return sd
    resolve = lora.kohya_resolver(module_paths)
    out: dict[str, torch.Tensor] = {}
    for base, (down, up) in lora.fold_alpha(sd, CHECKPOINT_PREFIXES).items():
        name = "diffusion_model." + resolve(base)
        out[f"{name}.lora_A.weight"] = down
        out[f"{name}.lora_B.weight"] = up
    return out


def _apply_offload(
    pipe: Any, device: str, offload: schemas.CpuOffloadMode, extra: dict[str, torch.nn.Module] | None = None
) -> list[Any]:
    """`extra` holds components kept outside the pipeline; they run first, before the pipeline's text encoder."""
    extra = extra or {}
    if offload == "off":
        pipe.to(device)
        loading.check_cancelled()
        if extra:
            loading.report_phase("moving_to_gpu")
            for mod in extra.values():
                mod.to(device)
                loading.check_cancelled()
        return []

    loading.report_phase("setting_up_offload")
    with offload_mod.time_offload:
        dev = torch.device(device)
        exec_device = torch.device(f"{dev.type}:0") if dev.type != "cpu" and dev.index is None else dev
        modules = [*extra.values(), *(getattr(pipe, name, None) for name in _OFFLOAD_ORDER)]
        # accelerate's hooks fail on a module without parameters, which has nothing to offload anyway
        modules = [
            mod for mod in modules if isinstance(mod, torch.nn.Module) and next(mod.parameters(), None) is not None
        ]
        if offload == "model":
            hooks: list[Any] = []
            prev_hook = None
            for mod in modules:
                loading.check_cancelled()
                _, prev_hook = cpu_offload_with_hook(mod, exec_device, prev_module_hook=prev_hook)
                hooks.append(prev_hook)
            loading.check_cancelled()
            return hooks
        if offload == "streaming":
            offload_mod.apply_streaming_offload(pipe, exec_device, pipe.transformer.transformer_blocks)
            offload_mod.apply_streaming_offload(SimpleNamespace(components=extra), exec_device)
            loading.check_cancelled()
            return []

        blocks = pipe.transformer.transformer_blocks
        with offload_mod.detached_modules(modules, blocks):
            for mod in modules:
                loading.check_cancelled()
                cpu_offload(mod, exec_device, offload_buffers=len(mod._parameters) > 0)
        loading.check_cancelled()
        offload_mod.stream_blocks(blocks, exec_device, prefetch=False)
        loading.check_cancelled()
        return []


def t5_weighted_ids(tokenizer: Any, chunks: list[prompt_syntax.Chunk]) -> tuple[torch.Tensor, torch.Tensor] | None:
    """T5 ids of the plain prompt, as diffusers tokenizes it, and each token's weight; None if every weight is 1.

    The text is tokenized whole: SentencePiece adds a word-start token to every separately tokenized piece.
    """
    char_weights: list[float] = []
    for chunk in chunks:
        for text, weight in chunk:
            char_weights += [weight] * len(text)
        char_weights.append(1.0)  # the space plain_text() puts between chunks
    enc = tokenizer(
        prompt_syntax.plain_text(chunks),
        return_offsets_mapping=True,
        truncation=True,
        max_length=_MAX_SEQUENCE_LENGTH,
    )
    weights = [char_weights[end - 1] if end > start else 1.0 for start, end in enc.offset_mapping]
    if all(w == 1 for w in weights):
        return None
    return torch.tensor([enc.input_ids]), torch.tensor(weights)


class T5WeightsStep(AnimaTextConditioningStep):
    """Conditions on the plain prompt's T5 ids and scales each T5 token's output by its weight."""

    def __init__(self) -> None:
        super().__init__()
        self.weighted: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # by output prefix, set per generation

    def __call__(self, components: Any, state: PipelineState) -> tuple[Any, PipelineState]:
        for prefix, (ids, _) in self.weighted.items():
            state.set(f"{prefix}t5_input_ids", ids)
            state.set(f"{prefix}t5_attention_mask", torch.ones_like(ids))
        components, state = super().__call__(components, state)
        for prefix, (_, weights) in self.weighted.items():
            if (embeds := state.get(f"{prefix}prompt_embeds")) is not None:
                self.scale(components, embeds, weights)
        return components, state

    def scale(self, components: Any, embeds: torch.Tensor, weights: torch.Tensor) -> None:
        scale_tokens(embeds, weights)


def scale_tokens(embeds: torch.Tensor, weights: torch.Tensor) -> None:
    embeds[:, : len(weights)] *= weights.to(embeds)[:, None]


def disable_progress_bars(pipe: Any) -> None:
    # ModularPipeline.set_progress_bar_config only reaches top-level blocks; the denoise loop is nested
    blocks = [pipe._blocks]  # pipe.blocks returns a copy
    while blocks:
        block = blocks.pop()
        if hasattr(block, "set_progress_bar_config"):
            block.set_progress_bar_config(disable=True)
        blocks.extend(block.sub_blocks.values())


class _CachedTextEncoderStep(AnimaTextEncoderStep):
    """Caches Qwen3 prompt embeddings across generations while re-tokenizing T5 ids each time."""

    @staticmethod
    def _get_qwen_prompt_embeds(
        components: Any,
        prompt: str | list[str],
        max_sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompts = (prompt,) if isinstance(prompt, str) else tuple(prompt)
        key = (prompts, max_sequence_length, dtype, lora.weights_key(components.text_encoder))
        return components._prompt_cache.get(
            key,
            lambda: AnimaTextEncoderStep._get_qwen_prompt_embeds(
                components, prompt, max_sequence_length, device, dtype
            ),
            device,
        )


def _shallow(dit: CosmosTransformer3DModel, _tap: cache.Tap, *args: Any, **kwargs: Any) -> torch.Tensor:
    blocks = dit.transformer_blocks
    dit.transformer_blocks = torch.nn.ModuleList()
    try:
        # not dit.forward, where Anima 3.8B builds the text conditioning only the blocks read
        return CosmosTransformer3DModel.forward(dit, *args, **kwargs)[0]
    finally:
        dit.transformer_blocks = blocks


CACHE_SEAM = cache.Seam(
    tap=cache.tap_between("patch_embed", "norm_out"),
    shallow=_shallow,
    time_module=lambda dit: dit.time_embed,
    time_embedding=lambda embed, t: embed(torch.empty(0), t / 1000)[0],
)


class AnimaRunner:
    """Adapter around diffusers' AnimaModularPipeline adding step progress and cancellation."""

    def __init__(
        self,
        pipe: Any,
        device: str,
        offload_hooks: list[Any],
        t5_step: T5WeightsStep,
        denoiser_cache: cache.DenoiserCache | None = None,
    ) -> None:
        self.pipe = pipe
        self.device = device
        self.denoiser_cache = denoiser_cache
        self._offload_hooks = offload_hooks
        self._t5_step = t5_step
        self._prompt_cache = pipe._prompt_cache = runtime.PromptCache()

    def generate(
        self,
        p: GenerateParams,
        on_step: Callable[[int], None],
        cancelled: Callable[[], bool],
        on_status: schemas.OnStatus | None = None,
        on_total_steps: Callable[[int], None] | None = None,
        on_latents: Callable[[torch.Tensor], None] | None = None,
        rng_device: str | None = None,
        seeds: list[int] | None = None,
    ) -> tuple[list[Image.Image], dict[str, Any]]:
        batch_seeds = seeds or [p.seed]
        generator = runtime.make_generators(batch_seeds, rng_device or self.device)
        prompt, negative_prompt = p.prompt, p.negative_prompt or ""
        self._t5_step.weighted = {}
        if p.a1111_prompt:  # Qwen3 gets the text without syntax, the T5 tokens the weights
            texts = {"": prompt, "negative_": negative_prompt}
            for prefix, text in texts.items():
                chunks = prompt_syntax.parse(text)
                texts[prefix] = prompt_syntax.plain_text(chunks)
                if weighted := t5_weighted_ids(self.pipe.t5_tokenizer, chunks):
                    self._t5_step.weighted[prefix] = weighted
            prompt, negative_prompt = texts.values()
        self.pipe.update_components(
            guider=ClassifierFreeGuidance(guidance_scale=p.cfg),
            scheduler=make_shifted_flow_scheduler(p.sampler, p.scheduler, p.shift, generator),
        )
        try:
            with (
                self._prompt_cache.status(on_status),
                runtime.track_scheduler_steps(
                    self.pipe.scheduler,
                    on_step,
                    cancelled,
                    device=self.device,
                    expected_steps=p.steps,
                    on_status=on_status,
                    on_total_steps=on_total_steps,
                    on_latents=on_latents,
                ),
                cache.attach(self.denoiser_cache, p.cache, self.pipe.scheduler),
            ):
                images = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=p.width,
                    height=p.height,
                    num_inference_steps=p.steps,
                    num_images_per_prompt=len(batch_seeds),
                    generator=generator,
                    output="images",
                )
        finally:
            for hook in self._offload_hooks:
                hook.offload()
        return list(images), {}


def load(spec: loading.LoadSpec) -> AnimaRunner:
    """Load Anima component safetensors into an AnimaRunner."""
    raw_sd = loading.load_weights(spec.paths["diffusion_model"])
    module_paths = [loading.strip_any_prefix(k, CHECKPOINT_PREFIXES).removesuffix(".weight") for k in raw_sd]
    sds = list(split_diffusion_state_dict(raw_sd))  # popped, so that instantiate_and_load can free the tensors
    del raw_sd
    num_layers = num_transformer_blocks(sds[0])
    transformer = loading.instantiate_and_load(
        lambda: CosmosTransformer3DModel(**TRANSFORMER_CONFIG, num_layers=num_layers),
        lambda _: sds.pop(0),
        spec.dtype,
        "Anima Transformer",
        component="dit",
    )
    text_conditioner = loading.instantiate_and_load(
        AnimaTextConditioner,
        lambda _: sds.pop(),
        spec.dtype,
        "Anima Text Conditioner",
        component="te",
    )
    denoiser_cache = cache.DenoiserCache(transformer, CACHE_SEAM, "anima")
    pipe, hooks = build_pipe(spec, module_paths, transformer, text_conditioner)
    t5_step = T5WeightsStep()
    for core in pipe._blocks.sub_blocks["denoise"].sub_blocks.values():  # text2image and img2img
        core.sub_blocks["text_conditioning"] = t5_step
    return AnimaRunner(pipe, spec.device, offload_hooks=hooks, t5_step=t5_step, denoiser_cache=denoiser_cache)


def build_pipe(
    spec: loading.LoadSpec,
    module_paths: list[str],
    transformer: torch.nn.Module,
    text_conditioner: torch.nn.Module,
    extra: dict[str, torch.nn.Module] | None = None,
) -> tuple[Any, list[Any]]:
    """Load the shared Anima components around a transformer and text conditioner, then apply LoRAs and offload."""
    text_encoder = loading.instantiate_and_load(
        lambda: Qwen3Model(Qwen3Config(**_TEXT_ENCODER_CONFIG)),
        adapt_qwen3_state_dict(loading.load_weights(spec.paths["text_encoder"])),
        spec.dtype,
        "Anima Qwen3 Text Encoder",
        component="te1" if extra and "text_encoder_2" in extra else "te",
    )

    vae = loading.load_qwen_image_vae(spec.paths["vae"], spec.vae_dtype, "Anima VAE")

    tokenizer = loading.load_qwen_tokenizer(spec.tokenizer_dir / "text_encoder")
    t5_tokenizer = T5TokenizerFast.from_pretrained(
        str(spec.tokenizer_dir / "text_encoder" / "t5_tokenizer"), local_files_only=True
    )
    scheduler = make_shifted_flow_scheduler("Euler", "Simple", architectures.ARCHITECTURES["anima"].defaults.shift)

    pipe = AnimaAutoBlocks().init_pipeline()
    assert isinstance(pipe._blocks.sub_blocks["text_encoder"], AnimaTextEncoderStep)
    pipe._blocks.sub_blocks["text_encoder"] = _CachedTextEncoderStep()
    pipe.update_components(
        transformer=transformer,
        text_conditioner=text_conditioner,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        t5_tokenizer=t5_tokenizer,
        vae=vae,
        scheduler=scheduler,
    )
    disable_progress_bars(pipe)
    offload_mod.move_and_load_loras(
        pipe, spec.device, spec.offload, spec.loras, lambda sd: adapt_lora_state_dict(sd, module_paths)
    )
    return pipe, _apply_offload(pipe, spec.device, spec.offload, extra)
