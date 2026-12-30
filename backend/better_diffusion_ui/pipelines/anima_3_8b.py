"""Anima 3.8B: Anima's DiT expanded to 52 blocks, conditioned on Qwen3.5-4B through Semantic Connector v2.

Port of the connector in github.com/GumGum10/comfyui-anima-3-8B (MIT). The connector reads the diffusion
timestep, so the text conditioning is rebuilt inside every transformer call instead of once per prompt.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from diffusers import CosmosTransformer3DModel
from diffusers.models import AnimaTextConditioner
from diffusers.models.condition_embedders.condition_embedder_anima import AnimaTextConditionerAttention
from diffusers.modular_pipelines import PipelineState
from diffusers.modular_pipelines.anima.denoise import AnimaLoopBeforeDenoiser
from PIL import Image
from torch import nn
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

from .. import prompt_syntax
from ..models import GenerateParams
from . import anima, cache, loading, lora, quant, runtime

QWEN35_LAYERS = (7, 15, 23, 31)
_QWEN35_PAD = 151643
_QWEN35_MAX_TOKENS = 1024
_CONNECTOR = "anima_v2_connector."
# Non-default values from Qwen/Qwen3.5-4B's text_config
_QWEN35_CONFIG = {
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default"},
}


def _timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the [0, 1] flow timestep, scaled to the 0-1000 range."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / half)
    angles = timesteps.float().reshape(-1, 1) * 1_000.0 * freqs
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class _Attention(nn.Module):
    def __init__(self, dim: int, context_dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(context_dim, dim, bias=False)
        self.v_proj = nn.Linear(context_dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q, k, v = (
            x.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for x in (self.q_proj(query), self.k_proj(context), self.v_proj(context))
        )
        return self.o_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class _ResamplerBlock(nn.Module):
    def __init__(self, dim: int, qwen_dim: int, heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.source_norm = nn.LayerNorm(qwen_dim)
        self.cross_attention = _Attention(dim, qwen_dim, heads)
        self.self_attention = _Attention(dim, dim, heads)
        self.mlp_in = nn.Linear(dim, 2 * mlp_dim, bias=False)
        self.mlp_out = nn.Linear(mlp_dim, dim, bias=False)
        self.time_modulation = nn.Linear(dim, 6 * dim)

    def forward(self, queries: torch.Tensor, qwen: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        mods = self.time_modulation(F.silu(time)).unsqueeze(1).chunk(6, dim=-1)
        norm = lambda x, scale, shift: F.layer_norm(x, x.shape[-1:]) * (1 + scale) + shift
        queries = queries + self.cross_attention(norm(queries, mods[0], mods[1]), self.source_norm(qwen))
        x = norm(queries, mods[2], mods[3])
        queries = queries + self.self_attention(x, x)
        gate, value = self.mlp_in(norm(queries, mods[4], mods[5])).chunk(2, dim=-1)
        return queries + self.mlp_out(F.silu(gate) * value)


class _SemanticResampler(nn.Module):
    """Compresses the four Qwen3.5 layer streams into 64 timestep-dependent semantic tokens."""

    def __init__(self, qwen_dim=2560, out_dim=1024, layers=4, queries=64, blocks=6, dim=2048, heads=16, mlp_dim=5632):
        super().__init__()
        self.query_tokens = nn.Parameter(torch.empty(1, queries, dim))
        self.layer_embeddings = nn.Parameter(torch.empty(layers, 1, qwen_dim))
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([_ResamplerBlock(dim, qwen_dim, heads, mlp_dim) for _ in range(blocks)])
        self.output_norm = nn.LayerNorm(dim)
        self.output_projection = nn.Linear(dim, out_dim, bias=False)

    def forward(self, states: list[torch.Tensor], timesteps: torch.Tensor) -> torch.Tensor:
        qwen = torch.cat([s + e for s, e in zip(states, self.layer_embeddings)], dim=1)
        time = self.time_mlp(_timestep_embedding(timesteps, self.query_tokens.shape[-1]).to(qwen.dtype))
        queries = self.query_tokens.expand(qwen.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, qwen, time)
        return self.output_projection(self.output_norm(queries))


def _rms_norms(dim: int, count: int) -> nn.ModuleList:
    return nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(count)])


def _cross_attentions(context_dim: int, count: int) -> nn.ModuleList:
    return nn.ModuleList([AnimaTextConditionerAttention(1024, context_dim, 16, 64) for _ in range(count)])


class _QualityAnchor(nn.Module):
    """The frozen v1 adapter: one Qwen3.5 cross-attention residual after each native adapter block."""

    def __init__(self, blocks: int = 6, qwen_dim: int = 2560, layers: int = 4) -> None:
        super().__init__()
        self.layer_mix_logits = nn.Parameter(torch.empty(blocks, layers))
        self.query_norms = _rms_norms(1024, blocks)
        self.source_norms = _rms_norms(qwen_dim, blocks)
        self.semantic_attentions = _cross_attentions(qwen_dim, blocks)

    def forward(self, semantic: list[torch.Tensor]) -> list[torch.Tensor]:
        """Each block's learned mix of the Qwen3.5 layer streams, normalized."""
        mix = self.layer_mix_logits.float().softmax(dim=-1).to(semantic[0].dtype)
        return [norm(sum(s * mix[i, j] for j, s in enumerate(semantic))) for i, norm in enumerate(self.source_norms)]


class SemanticConnector(nn.Module):
    def __init__(self, blocks: int = 6) -> None:
        super().__init__()
        self.quality_anchor = _QualityAnchor(blocks)
        self.semantic_resampler = _SemanticResampler()
        self.v2_query_norms = _rms_norms(1024, blocks)
        self.v2_semantic_norms = _rms_norms(1024, blocks)
        self.v2_attentions = _cross_attentions(1024, blocks)


class Anima38BTransformer(CosmosTransformer3DModel):
    """Anima's DiT that owns the native text adapter and the connector, since both run on every call.

    encoder_hidden_states is a [B, 1, 1] index into `prompts`, set by `PromptSlot` in place of the embeddings.
    """

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self.llm_adapter = AnimaTextConditioner()
        self.anima_v2_connector = SemanticConnector()
        self.prompts: list[dict[str, Any]] = []
        self._prompt_slots: list[tuple[torch.Tensor, list[int]]] = []
        # The positive prompt's Qwen3.5 states, set by the runner; _BindSemanticStep attaches them to `prompts`
        self.semantic: list[torch.Tensor] = []
        self._uniform_timestep = False

    def add_prompt(self, **native: torch.Tensor) -> torch.Tensor:
        """Store one prompt's native adapter inputs; returns its index."""
        index = len(self.prompts)
        self.prompts.append(native)
        source = native["source"]
        slot = torch.full((source.shape[0], 1, 1), index, dtype=source.dtype, device=source.device)
        self._prompt_slots.append((slot, [index] * source.shape[0]))
        return slot

    def condition(self, prompt: dict[str, Any], timesteps: torch.Tensor) -> torch.Tensor:
        context = self._condition(prompt, timesteps)
        if (weights := prompt.get("weights")) is not None:
            anima.scale_tokens(context, weights)
        return context

    def _condition(self, prompt: dict[str, Any], timesteps: torch.Tensor) -> torch.Tensor:
        adapter, conn = self.llm_adapter, self.anima_v2_connector
        anchor = conn.quality_anchor
        dtype = adapter.embed.weight.dtype
        source = prompt["source"].to(dtype)
        if "semantic" not in prompt:
            return adapter(source, prompt["target_ids"], prompt["target_mask"], prompt["source_mask"])
        semantic = [s.to(dtype) for s in prompt["semantic"]]
        target_mask = adapter._prepare_attention_mask(prompt["target_mask"])
        source_mask = adapter._prepare_attention_mask(prompt["source_mask"])
        bank = conn.semantic_resampler(semantic, timesteps)
        anchor_sources = anchor(semantic)

        x = adapter.in_proj(adapter.embed(prompt["target_ids"]).to(dtype))
        rope = lambda length: adapter.rotary_emb(x, torch.arange(length, device=x.device).unsqueeze(0))
        query_rope, source_rope = rope(x.shape[1]), rope(source.shape[1])
        semantic_rope, bank_rope = rope(semantic[0].shape[1]), rope(bank.shape[1])
        for i, block in enumerate(adapter.blocks):
            x = block(
                x,
                source,
                target_attention_mask=target_mask,
                source_attention_mask=source_mask,
                position_embeddings=query_rope,
                source_position_embeddings=source_rope,
            )
            x = x + anchor.semantic_attentions[i](
                anchor.query_norms[i](x),
                encoder_hidden_states=anchor_sources[i],
                position_embeddings=query_rope,
                encoder_position_embeddings=semantic_rope,
            )
            x = x + conn.v2_attentions[i](
                conn.v2_query_norms[i](x),
                encoder_hidden_states=conn.v2_semantic_norms[i](bank),
                position_embeddings=query_rope,
                encoder_position_embeddings=bank_rope,
            )
        x = adapter.norm(adapter.out_proj(x))
        if target_mask is not None:
            x = x * target_mask.squeeze(1).squeeze(1).to(x).unsqueeze(-1)
        return F.pad(x, (0, 0, 0, max(0, adapter.config.min_sequence_length - x.shape[1])))

    # Eager: compiled, the prompt index and prompt length would specialize and recompile the whole DiT graph
    @torch.compiler.disable
    def context(self, timestep: torch.Tensor, prompt_index: torch.Tensor) -> torch.Tensor:
        timesteps = timestep.reshape(timestep.shape[0], -1)[:, 0]
        rows = next((r for slot, r in self._prompt_slots if prompt_index is slot), None)
        if rows is None:
            rows = prompt_index[:, 0, 0].long().tolist()
            self._prompt_slots.append((prompt_index, rows))
        if len(rows) > 1 and len(set(rows)) == 1 and self._uniform_timestep:
            context = self.condition(self.prompts[rows[0]], timesteps[:1]).expand(len(rows), -1, -1)
        else:
            context = torch.cat([self.condition(self.prompts[i], timesteps[r : r + 1]) for r, i in enumerate(rows)])
        return context.to(prompt_index.dtype)

    def forward(
        self, hidden_states: torch.Tensor, timestep: torch.Tensor, encoder_hidden_states: torch.Tensor, **kwargs: Any
    ):
        return super().forward(hidden_states, timestep, self.context(timestep, encoder_hidden_states), **kwargs)


class PromptSlot(nn.Module):
    """Stands in for the pipeline's text conditioner, handing the transformer a prompt index instead."""

    def __init__(self, transformer: Anima38BTransformer) -> None:
        super().__init__()
        object.__setattr__(self, "_transformer", transformer)  # not a submodule, so offload never moves the DiT

    @property
    def dtype(self) -> torch.dtype:
        return self._transformer.dtype

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        return self._transformer.add_prompt(
            source=source_hidden_states,
            target_ids=target_input_ids,
            target_mask=target_attention_mask,
            source_mask=source_attention_mask,
        )

    def load_lora_adapter(self, *args: Any, **kwargs: Any) -> None:
        raise ValueError("LoRAs that train the text adapter (llm_adapter) are not supported for Anima 3.8B")


class _BindSemanticStep(anima.T5WeightsStep):
    """Pairs the positive prompt with its Qwen3.5 states by output name, whatever order diffusers runs them in.

    The negative prompt keeps native Anima conditioning; Semantic Connector v2 only conditions the positive prompt.
    """

    def scale(self, components: Any, embeds: torch.Tensor, weights: torch.Tensor) -> None:
        for index in embeds[:, 0, 0].long().tolist():  # embeds holds prompt indices; condition() applies the weights
            components.transformer.prompts[index]["weights"] = weights

    def __call__(self, components: Any, state: PipelineState) -> tuple[Any, PipelineState]:
        components, state = super().__call__(components, state)
        transformer = components.transformer
        for key in ("prompt_embeds", "negative_prompt_embeds"):
            if (slot := state.get(key)) is not None and not any(slot is s for s, _ in transformer._prompt_slots):
                transformer._prompt_slots.append((slot, slot[:, 0, 0].long().tolist()))
        pos_slot = state.get("prompt_embeds")
        pos_rows = next(r for slot, r in transformer._prompt_slots if slot is pos_slot)
        transformer.prompts[pos_rows[0]]["semantic"] = transformer.semantic
        return components, state


class _ExactTimestepStep(AnimaLoopBeforeDenoiser):
    """Keeps the timestep fp32; diffusers rounds it to bf16, which the connector's x1000 sinusoid amplifies."""

    def __call__(self, components: Any, block_state: Any, i: int, t: torch.Tensor) -> tuple[Any, Any]:
        components, block_state = super().__call__(components, block_state, i, t)
        if (transformer := getattr(components, "transformer", None)) is not None:
            transformer._uniform_timestep = True
        timestep = t.expand(block_state.latents.shape[0]).float()
        block_state.timestep = timestep / components.scheduler.config.num_train_timesteps
        return components, block_state


class _Zero(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


def build_qwen35_encoder() -> Qwen3_5TextModel:
    """Qwen3.5-4B up to layer 31's attention: the checkpoint drops that layer's MLP, the final norm and the head."""
    model = Qwen3_5TextModel(Qwen3_5TextConfig(**_QWEN35_CONFIG))
    last = model.layers[QWEN35_LAYERS[-1]]
    last.post_attention_layernorm, last.mlp = nn.Identity(), _Zero()
    model.norm = nn.Identity()
    return model


def adapt_qwen35_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Qwen3.5-4B weights for build_qwen35_encoder(); unscaled fp8 linears stay fp8 and dequantize per forward."""
    dropped = (f"layers.{QWEN35_LAYERS[-1]}.mlp.", f"layers.{QWEN35_LAYERS[-1]}.post_attention_layernorm.")
    adapted: dict[str, Any] = {}
    for raw_key, tensor in raw_sd.items():
        key = loading.strip_any_prefix(raw_key, ("model.language_model.", "model."))
        # norm.* here is the old v1 adapter's projection head (or a full model's final norm), unused by v2
        if key.startswith(("norm.", "lm_head.", *dropped)):
            continue
        adapted[key] = quant.wrap_unscaled_fp8(key, tensor)
    return adapted


def encode_semantic(encoder: Qwen3_5TextModel, tokenizer: Any, text: str, device: str) -> list[torch.Tensor]:
    """Raw hidden states after Qwen3.5 layers 7/15/23/31 for one prompt, without special tokens or a template."""
    ids = tokenizer(text, add_special_tokens=False).input_ids[:_QWEN35_MAX_TOKENS] or [_QWEN35_PAD]
    states = encoder(input_ids=torch.tensor([ids], device=device), output_hidden_states=True).hidden_states
    return [states[i + 1] for i in QWEN35_LAYERS]


def adapt_bundle_state_dict(raw_sd: dict[str, Any]) -> dict[str, Any]:
    """Map a Semantic Connector v2 bundle onto Anima38BTransformer's state dict."""
    connector = {}
    for key in list(raw_sd):
        bare = loading.strip_any_prefix(key, anima.CHECKPOINT_PREFIXES)
        if bare.startswith(_CONNECTOR):
            connector[bare] = raw_sd.pop(key)
    if not connector:
        raise ValueError("not an Anima 3.8B checkpoint: it has no Semantic Connector v2 (anima_v2_connector) weights")
    transformer_sd, conditioner_sd = anima.split_diffusion_state_dict(raw_sd)
    return transformer_sd | {f"llm_adapter.{k}": v for k, v in conditioner_sd.items()} | connector


class Anima38BRunner(anima.AnimaRunner):
    """AnimaRunner plus the Qwen3.5 encoder, which the Anima pipeline has no component slot for."""

    def __init__(
        self,
        pipe: Any,
        device: str,
        offload_hooks: list[Any],
        text_encoder_2: Qwen3_5TextModel,
        tokenizer: Any,
        t5_step: anima.T5WeightsStep,
        denoiser_cache: cache.DenoiserCache | None = None,
    ) -> None:
        super().__init__(pipe, device, offload_hooks, t5_step, denoiser_cache)
        self.text_encoder_2 = text_encoder_2
        self.tokenizer = tokenizer
        self._semantic_cache = runtime.PromptCache()

    def generate(
        self, p: GenerateParams, on_step: Callable[[int], None], cancelled: Callable[[], bool], **kwargs: Any
    ) -> tuple[list[Image.Image], dict[str, Any]]:
        transformer = self.pipe.transformer
        transformer.prompts, transformer._prompt_slots = [], []
        transformer._uniform_timestep = False
        on_status = kwargs.get("on_status")
        try:
            try:
                with torch.inference_mode():
                    prompt = prompt_syntax.plain_text(prompt_syntax.chunks_of(p.prompt, p.a1111_prompt))

                    def encode() -> list[torch.Tensor]:
                        out = encode_semantic(self.text_encoder_2, self.tokenizer, prompt, self.device)
                        if self._offload_hooks:
                            self._offload_hooks[0].offload()
                        return out

                    with self._semantic_cache.status(on_status):
                        transformer.semantic = self._semantic_cache.get(
                            (prompt, lora.weights_key(self.text_encoder_2)),
                            encode,
                            self.device,
                        )
            except BaseException:
                for hook in self._offload_hooks:
                    hook.offload()
                raise
            return super().generate(p, on_step, cancelled, **kwargs)
        finally:
            transformer.prompts, transformer.semantic, transformer._prompt_slots = [], [], []
            transformer._uniform_timestep = False


def load(spec: loading.LoadSpec) -> Anima38BRunner:
    """Load Anima 3.8B component safetensors into an Anima38BRunner."""
    raw_sd = loading.load_weights(spec.paths["diffusion_model"])
    module_paths = [loading.strip_any_prefix(k, anima.CHECKPOINT_PREFIXES).removesuffix(".weight") for k in raw_sd]
    sds = [adapt_bundle_state_dict(raw_sd)]  # popped, so that instantiate_and_load can free the tensors
    del raw_sd
    num_layers = anima.num_transformer_blocks(sds[0])
    transformer = loading.instantiate_and_load(
        lambda: Anima38BTransformer(**anima.TRANSFORMER_CONFIG, num_layers=num_layers),
        lambda _: sds.pop(),
        spec.dtype,
        "Anima 3.8B Transformer",
        component="dit",
    )
    denoiser_cache = cache.DenoiserCache(transformer, anima.CACHE_SEAM, "anima_3_8b")
    text_encoder_2 = loading.instantiate_and_load(
        build_qwen35_encoder,
        adapt_qwen35_state_dict(loading.load_weights(spec.paths["text_encoder_2"])),
        spec.dtype,
        "Anima 3.8B Qwen3.5 Text Encoder",
        component="te2",
    )
    pipe, hooks = anima.build_pipe(
        spec, module_paths, transformer, PromptSlot(transformer), {"text_encoder_2": text_encoder_2}
    )
    t5_step = _BindSemanticStep()
    for core in pipe._blocks.sub_blocks["denoise"].sub_blocks.values():  # text2image and img2img
        core.sub_blocks["text_conditioning"] = t5_step
        core.sub_blocks["denoise"].sub_blocks["before_denoiser"] = _ExactTimestepStep()
    tokenizer = loading.load_qwen_tokenizer(spec.tokenizer_dir / "text_encoder_2")
    return Anima38BRunner(pipe, spec.device, hooks, text_encoder_2, tokenizer, t5_step, denoiser_cache)
