"""Supported model architectures, sampler tables, and Hugging Face weight/tokenizer registries."""

from __future__ import annotations

from .schemas import (
    ArchitectureId,
    ArchitectureInfo,
    ArchitectureVariant,
    CacheOptions,
    ComponentCode,
    ComponentSlot,
    DeepCacheCache,
    DefaultWeightSource,
    EasyCache,
    HiCacheCache,
    ModuleWeights,
    SamplingOptions,
    SeaCache,
    Size,
    SpecKCastCache,
    SpectrumCache,
    TaylorSeerCache,
    TeaCache,
    TokenizerSource,
)

_SIGMA_SCHEDULES = ["Automatic", "Karras", "Exponential", "Beta", "SGM Uniform"]
_SPACING_SCHEDULES = ["Automatic", "SGM Uniform"]
# sampler -> supported schedule types (first is the default)
SDXL_SAMPLERS: dict[str, list[str]] = {
    "Euler a": _SPACING_SCHEDULES,
    "Euler": _SIGMA_SCHEDULES,
    "LMS": _SIGMA_SCHEDULES,
    "Heun": _SIGMA_SCHEDULES,
    "DPM2": _SIGMA_SCHEDULES,
    "DPM2 a": _SIGMA_SCHEDULES,
    "DPM++ 2S": ["Automatic", "Karras", "Exponential", "Beta"],
    "DPM++ SDE": _SIGMA_SCHEDULES,
    "DPM++ 2M": _SIGMA_SCHEDULES,
    "DPM++ 2M SDE": _SIGMA_SCHEDULES,
    "DPM++ 2M SDE Heun": _SIGMA_SCHEDULES,
    "DPM++ 3M SDE": _SIGMA_SCHEDULES,
    "DEIS": _SIGMA_SCHEDULES,
    # Beta overshoots it far more than Karras at few steps (4 steps: ~14x the target std vs ~3.7x)
    "SA-Solver": ["Automatic", "Karras", "Exponential", "SGM Uniform"],
    "ER SDE": _SIGMA_SCHEDULES,
    "RES Multistep": _SIGMA_SCHEDULES,
    "RES Multistep SDE": _SIGMA_SCHEDULES,
    "RES 3M": _SIGMA_SCHEDULES,
    "RES 2S": _SIGMA_SCHEDULES,
    "RES 3S": _SIGMA_SCHEDULES,
    "UniPC": _SIGMA_SCHEDULES,
    "DDIM": _SPACING_SCHEDULES,
    "DDPM": _SPACING_SCHEDULES,
    "PLMS": _SPACING_SCHEDULES,
    "LCM": _SPACING_SCHEDULES,
    "TCD": _SPACING_SCHEDULES,
}
DEFAULT_SDXL_SAMPLER = "Euler a"
# these diffusers schedulers lack rescale_betas_zero_snr, which v-prediction SDXL needs
SDXL_NO_V_PRED_SAMPLERS = ["LMS", "Heun", "DPM2", "DPM2 a", "DPM++ 2S", "DPM++ SDE", "DEIS", "SA-Solver", "PLMS"]
# zero terminal SNR puts sigma_max at ~4096, so these spend most steps where the image has no signal
SDXL_NO_V_PRED_SCHEDULES = ["Karras", "Exponential"]
FLOW_SAMPLERS = [
    "Euler",
    "Euler a",
    "Heun",
    "DPM++ 2S",
    "DPM++ 2M",
    "DPM++ 2M SDE",
    "DPM++ 2M SDE Heun",
    "DPM++ 3M SDE",
    "DEIS",
    "SA-Solver",
    "ER SDE",
    "RES Multistep",
    "RES Multistep SDE",
    "RES 3M",
    "RES 2S",
    "RES 3S",
    "UniPC",
    "LCM",
]
# schedules of pipelines.schedulers.make_shifted_flow_scheduler
SHIFTED_FLOW_SAMPLERS: dict[str, list[str]] = {s: ["Simple", "Karras", "Exponential", "Beta"] for s in FLOW_SAMPLERS}
# the Anima 3.8B model card recommends RES Multistep with Beta
ANIMA_3_8B_SAMPLERS: dict[str, list[str]] = {s: ["Beta", "Simple", "Karras", "Exponential"] for s in FLOW_SAMPLERS}
# "Automatic" uses MOSS-Image's snapped training grid, whose last step before 0 is ~3-5x longer in log sigma than
# the one before it, so solvers that overshoot extrapolating across it only get the continuous schedules
_MOSS_NATIVE_SAMPLERS = {"Euler", "Euler a", "Heun", "DPM++ 2S", "DEIS", "ER SDE", "RES 2S", "RES 3S", "LCM"}
MOSS_IMAGE_SAMPLERS: dict[str, list[str]] = {
    s: ["Automatic", *SHIFTED_FLOW_SAMPLERS[s]] if s in _MOSS_NATIVE_SAMPLERS else SHIFTED_FLOW_SAMPLERS[s]
    for s in FLOW_SAMPLERS
}

MOSS_CONFIG_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
# Pinned: the loader understands this snapshot's unsloth_prequant formats
UNSLOTH_MOSS_REVISIONS = {
    "SFT": "8fb0d8c3a126cfd1406acaf96698dbfe9d99b680",
    "Base": "599ababd2e98f69839d83bbeb1dc81bb2cc63996",
}
QWEN35_4B_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN3_VL_4B_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
Z_IMAGE_REVISION = "04cc4abb7c5069926f75c9bfde9ef43d49423021"
Z_IMAGE_TURBO_REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
# Pinned: the loader understands this snapshot's Semantic Connector v2 bundle
ANIMA_3_8B_REVISION = "3ef641256377dc4e7efbf35d426ca31c1fe5180b"

_ANIMA_TOKENIZER = TokenizerSource(
    "circlestone-labs/Anima-Base-v1.0-Diffusers",
    {
        "text_encoder/tokenizer.json": "tokenizer/tokenizer.json",
        "text_encoder/t5_tokenizer/tokenizer.json": "t5_tokenizer/tokenizer.json",
    },
)
_Z_IMAGE_TOKENIZER = TokenizerSource(
    "Tongyi-MAI/Z-Image-Turbo",
    {
        "text_encoder/tokenizer.json": "tokenizer/tokenizer.json",
        "text_encoder/tokenizer_config.json": "tokenizer/tokenizer_config.json",  # has the chat template
    },
    revision=Z_IMAGE_TURBO_REVISION,
)
TOKENIZER_SOURCES: dict[str, tuple[TokenizerSource, ...]] = {
    "sdxl": (
        TokenizerSource(
            "stabilityai/stable-diffusion-xl-base-1.0",
            {
                "text_encoder/vocab.json": "tokenizer/vocab.json",
                "text_encoder/merges.txt": "tokenizer/merges.txt",
            },
        ),
    ),
    "anima": (_ANIMA_TOKENIZER,),
    "anima_3_8b": (
        _ANIMA_TOKENIZER,
        TokenizerSource(
            "Qwen/Qwen3.5-4B",
            {"text_encoder_2/tokenizer.json": "tokenizer.json"},
            revision=QWEN35_4B_REVISION,
        ),
    ),
    "moss_image": (
        TokenizerSource(
            "OpenMOSS-Team/MOSS-Image-SFT",
            {
                "text_encoder/tokenizer.json": "tokenizer/tokenizer.json",
                "text_encoder/chat_template.jinja": "tokenizer/chat_template.jinja",
            },
            revision=MOSS_CONFIG_REVISION,
        ),
    ),
    # Krea's repos are gated; Krea 2 uses the unmodified Qwen3-VL-4B tokenizer
    "krea2": (
        TokenizerSource(
            "Qwen/Qwen3-VL-4B-Instruct",
            {"text_encoder/tokenizer.json": "tokenizer.json"},
            revision=QWEN3_VL_4B_REVISION,
        ),
    ),
    "z_image": (_Z_IMAGE_TOKENIZER,),
}

_SDXL_UNET = {"denoiser": ModuleWeights(Size(2567463684), Size(46260484), Size(49164800), Size(29492480))}
_SDXL_CLIP_L = {"text_encoder": ModuleWeights(Size(123060480), Size(38006016), Size(7087872), Size(37945344))}
_SDXL_CLIP_G = {"text_encoder_2": ModuleWeights(Size(694659840), Size(64981760), Size(19677440), Size(63242240))}
_SDXL_VAE = {"vae": ModuleWeights(Size(83653864), Size(83653864), Size(0), Size(2359808))}
_ANIMA_2B = {
    "denoiser": ModuleWeights(Size(1956405248), Size(18622464), Size(69206528), Size(16777216)),
    "conditioner": ModuleWeights(Size(134663680), Size(33949696), Size(16785664), Size(32899072)),
}
_MOSS_BF16 = {"denoiser": ModuleWeights(Size(5082308624), Size(99130384), Size(113284352), Size(56641536))}
_MOSS_8BIT = {
    "denoiser": ModuleWeights(
        Size(327301136, 4757673984), Size(99130384), Size(113284352), Size(56641536), quant_layer=50331648
    )
}

_ANIMA_TEXT_ENCODER = DefaultWeightSource(
    filename="qwen_3_06b_base.safetensors",
    repo_id="circlestone-labs/Anima",
    repo_file="split_files/text_encoders/qwen_3_06b_base.safetensors",
    weights={"text_encoder": ModuleWeights(Size(596049920), Size(155583488), Size(15730944), Size(155582464))},
)
# same weights as qwen_image_vae.safetensors in Anima / Krea 2 repos, which the loader also reads
_QWEN_IMAGE_VAE = DefaultWeightSource(
    filename="qwen_image_vae.safetensors",
    repo_id="Qwen/Qwen-Image",
    repo_file="vae/diffusion_pytorch_model.safetensors",
    weights={"vae": ModuleWeights(Size(126892531), Size(41699251), Size(7964160), Size(3981696))},
    revision="75e0b4be04f60ec59a75f475837eced720f823b6",
)
# Krea 2's text encoder is the unmodified Qwen3-VL-4B-Instruct
_QWEN3_VL_4B = DefaultWeightSource(
    filename="qwen3_vl_4b_instruct_bf16",
    repo_id="Qwen/Qwen3-VL-4B-Instruct",
    repo_file="model.safetensors.index.json",
    weights={"text_encoder": ModuleWeights(Size(4022468096), Size(388958720), Size(100930816), Size(388956160))},
    revision=QWEN3_VL_4B_REVISION,
)
_Z_IMAGE = {"denoiser": ModuleWeights(Size(6154908736), Size(11852352), Size(180910336), Size(39321600))}
# Z-Image and Z-Image Turbo share their text encoder and VAE
_QWEN3_4B = DefaultWeightSource(
    filename="qwen3_4b_bf16",
    repo_id="Tongyi-MAI/Z-Image-Turbo",
    repo_file="text_encoder/model.safetensors.index.json",
    weights={"text_encoder": ModuleWeights(Size(4022468096), Size(388958720), Size(100930816), Size(388956160))},
    revision=Z_IMAGE_TURBO_REVISION,
)
_FLUX_VAE = DefaultWeightSource(
    filename="flux1_vae.safetensors",
    repo_id="Tongyi-MAI/Z-Image-Turbo",
    repo_file="vae/diffusion_pytorch_model.safetensors",
    weights={"vae": ModuleWeights(Size(83819683), Size(10740515), Size(4721664), Size(2359808))},
    revision=Z_IMAGE_TURBO_REVISION,
)
DEFAULT_WEIGHT_SOURCES: dict[tuple[ArchitectureId, str], tuple[DefaultWeightSource, ...]] = {
    ("sdxl", "checkpoint"): (
        DefaultWeightSource(
            filename="sd_xl_base_1.0.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="sd_xl_base_1.0.safetensors",
            weights=_SDXL_UNET | _SDXL_CLIP_L | _SDXL_CLIP_G | _SDXL_VAE,
        ),
    ),
    ("sdxl", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
            weights=_SDXL_VAE,
        ),
    ),
    ("sdxl_split", "diffusion_model"): (
        DefaultWeightSource(
            filename="sdxl_base_1.0_unet_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="unet/diffusion_pytorch_model.fp16.safetensors",
            weights=_SDXL_UNET,
        ),
    ),
    ("sdxl_split", "text_encoder"): (
        DefaultWeightSource(
            filename="sdxl_clip_l_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder/model.fp16.safetensors",
            weights=_SDXL_CLIP_L,
        ),
    ),
    ("sdxl_split", "text_encoder_2"): (
        DefaultWeightSource(
            filename="sdxl_clip_g_fp16.safetensors",
            repo_id="stabilityai/stable-diffusion-xl-base-1.0",
            repo_file="text_encoder_2/model.fp16.safetensors",
            weights=_SDXL_CLIP_G,
        ),
    ),
    ("sdxl_split", "vae"): (
        DefaultWeightSource(
            filename="sdxl_vae.safetensors",
            repo_id="madebyollin/sdxl-vae-fp16-fix",
            repo_file="sdxl_vae.safetensors",
            weights=_SDXL_VAE,
        ),
    ),
    ("anima", "diffusion_model"): (
        DefaultWeightSource(
            filename="anima-aesthetic-v1.1.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
            weights=_ANIMA_2B,
        ),
        DefaultWeightSource(
            filename="anima-turbo-v1.2.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-turbo-v1.2.safetensors",
            weights=_ANIMA_2B,
        ),
        DefaultWeightSource(
            filename="anima-turbo-v1.2b.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-turbo-v1.2b.safetensors",
            weights=_ANIMA_2B,
        ),
        DefaultWeightSource(
            filename="anima-base-v1.0.safetensors",
            repo_id="circlestone-labs/Anima",
            repo_file="split_files/diffusion_models/anima-base-v1.0.safetensors",
            weights=_ANIMA_2B,
        ),
    ),
    ("anima", "text_encoder"): (_ANIMA_TEXT_ENCODER,),
    ("anima", "vae"): (_QWEN_IMAGE_VAE,),
    ("anima_3_8b", "diffusion_model"): (
        DefaultWeightSource(
            filename="Anima-3.8B-v1.1.safetensors",
            repo_id="lylogummy/Anima-3.8B",
            repo_file="difussion_models/Anima-3.8B-v1.1.safetensors",
            weights={"denoiser": ModuleWeights(Size(4404529475), Size(132449091), Size(95437824), Size(32899072))},
            revision=ANIMA_3_8B_REVISION,
        ),
    ),
    ("anima_3_8b", "text_encoder"): (_ANIMA_TEXT_ENCODER,),
    ("anima_3_8b", "text_encoder_2"): (
        DefaultWeightSource(
            filename="qwen35_4b.safetensors",
            repo_id="lylogummy/Anima-3.8B",
            repo_file="text_encoders/qwen35_4b.safetensors",
            weights={
                "text_encoder_2": ModuleWeights(
                    Size(640328704, 3498311680),
                    Size(639372288),
                    Size(38080, 112885760),
                    Size(635699200),
                    quant_layer=23592960,
                )
            },
            revision=ANIMA_3_8B_REVISION,
        ),
    ),
    ("anima_3_8b", "vae"): (_QWEN_IMAGE_VAE,),
    ("moss_image", "diffusion_model"): (
        DefaultWeightSource(
            filename="moss_image_sft_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
            weights=_MOSS_BF16,
        ),
        DefaultWeightSource(
            filename="moss_image_base_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-Base",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
            weights=_MOSS_BF16,
        ),
        *(
            DefaultWeightSource(
                filename=f"MOSS-Image-{variant}-{scheme}.safetensors",
                repo_id=f"unsloth/MOSS-Image-{variant}-FP8",
                repo_file=f"MOSS-Image-{variant}-{scheme}.safetensors",
                weights=_MOSS_8BIT,
                revision=UNSLOTH_MOSS_REVISIONS[variant],
            )
            for variant in ("SFT", "Base")
            for scheme in ("INT8-ConvRot", "INT8", "FP8")
        ),
    ),
    ("moss_image", "text_encoder"): (
        DefaultWeightSource(
            filename="qwen3.5_9b_bf16",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="text_encoder/model.safetensors.index.json",
            weights={
                "text_encoder": ModuleWeights(Size(7936684544), Size(1017122816), Size(218407104), Size(1017118720))
            },
        ),
        # Base and SFT share a byte-identical text encoder, so Unsloth publishes it once
        DefaultWeightSource(
            filename="MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors",
            repo_id="unsloth/MOSS-Image-SFT-FP8",
            repo_file="MOSS-Image-SFT-text_encoder-INT8-ConvRot.safetensors",
            weights={
                "text_encoder": ModuleWeights(
                    Size(2636116480, 5301609472),
                    Size(1017122816),
                    Size(67440832, 150995160),
                    Size(1017118720),
                    quant_layer=50331648,
                )
            },
            revision=UNSLOTH_MOSS_REVISIONS["SFT"],
        ),
    ),
    ("moss_image", "vae"): (
        DefaultWeightSource(
            filename="flux2-vae_small.safetensors",
            repo_id="OpenMOSS-Team/MOSS-Image-SFT",
            repo_file="vae/diffusion_pytorch_model.safetensors",
            weights={"vae": ModuleWeights(Size(62373347), Size(8147011), Size(4721664), Size(2359808))},
        ),
    ),
    ("krea2", "text_encoder"): (_QWEN3_VL_4B,),
    ("krea2", "vae"): (_QWEN_IMAGE_VAE,),
    ("z_image", "diffusion_model"): (
        DefaultWeightSource(
            filename="z_image_bf16",
            repo_id="Tongyi-MAI/Z-Image",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
            weights=_Z_IMAGE,
            revision=Z_IMAGE_REVISION,
        ),
        DefaultWeightSource(
            filename="z_image_turbo_fp32",
            repo_id="Tongyi-MAI/Z-Image-Turbo",
            repo_file="transformer/diffusion_pytorch_model.safetensors.index.json",
            weights=_Z_IMAGE,
            revision=Z_IMAGE_TURBO_REVISION,
        ),
    ),
    ("z_image", "text_encoder"): (_QWEN3_4B,),
    ("z_image", "vae"): (_FLUX_VAE,),
}


def _slot(
    arch_id: ArchitectureId,
    key: str,
    label: str,
    folder: str,
    *,
    required: bool = True,
) -> ComponentSlot:
    sources = DEFAULT_WEIGHT_SOURCES.get((arch_id, key), ())
    return ComponentSlot(
        key=key,
        label=label,
        folder=folder,
        required=required,
        default_files=[s.filename for s in sources],
    )


_SDXL_DEFAULTS = SamplingOptions(clip_skip=2, prediction="auto", cfg_rescale=0.0, a1111_prompt=True)


def _caches(
    *, warmup: int = 6, teacache: float, seacache: float, easycache: float, speckcast: float
) -> list[CacheOptions]:
    """Cache methods every denoiser supports; the warm-up and thresholds depend on the model and its default steps.

    The UI starts with the first one, which keeps its pace across finetunes because it only looks at the latents.
    """
    return [
        SeaCache(method="seacache", warmup=warmup, threshold=seacache),
        EasyCache(method="easycache", warmup=warmup, threshold=easycache),
        SpecKCastCache(method="speckcast", warmup=warmup, threshold=speckcast),
        TeaCache(method="teacache", warmup=warmup, threshold=teacache),
        SpectrumCache(method="spectrum", warmup=warmup),
        HiCacheCache(method="hicache", warmup=warmup),
        TaylorSeerCache(method="taylorseer", warmup=warmup),
    ]


_SDXL_CACHES = [
    *_caches(teacache=0.1, seacache=0.12, easycache=0.12, speckcast=0.15),
    DeepCacheCache(method="deepcache"),
]
_ANIMA_CACHES = _caches(teacache=0.1, seacache=0.2, easycache=0.08, speckcast=0.12)
_ANIMA_TURBO_CACHES = _caches(warmup=3, teacache=0.1, seacache=0.3, easycache=0.15, speckcast=0.5)
_ANIMA_3_8B_CACHES = _caches(teacache=0.4, seacache=0.3, easycache=0.3, speckcast=0.6)
_MOSS_CACHES = _caches(warmup=10, teacache=0.15, seacache=0.12, easycache=0.12, speckcast=0.12)
_KREA2_CACHES = _caches(teacache=0.15, seacache=0.2, easycache=0.12, speckcast=0.15)
_KREA2_TURBO_CACHES = _caches(warmup=3, teacache=0.15, seacache=0.3, easycache=0.12, speckcast=0.5)
_Z_IMAGE_CACHES = _caches(warmup=10, teacache=0.15, seacache=0.2, easycache=0.25, speckcast=0.15)
_Z_IMAGE_TURBO_CACHES = _caches(warmup=3, teacache=0.35, seacache=0.3, easycache=0.3, speckcast=0.5)


def _with_variants(variants: list[ArchitectureVariant], **kwargs) -> ArchitectureInfo:
    """Build an ArchitectureInfo whose top-level defaults mirror its first (default) variant."""
    default = variants[0]
    if default.default_sampler is not None:
        kwargs["default_sampler"] = default.default_sampler
    return ArchitectureInfo(
        default_steps=default.default_steps,
        default_cfg=default.default_cfg,
        defaults=default.defaults,
        caches=default.caches,
        variants=variants,
        **kwargs,
    )


ARCHITECTURES: dict[ArchitectureId, ArchitectureInfo] = {
    "sdxl": ArchitectureInfo(
        id="sdxl",
        label="SDXL",
        folder="sdxl",
        lora_folder="sdxl/lora",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl", "checkpoint", "Checkpoint", "sdxl/checkpoint"),
            _slot("sdxl", "vae", "VAE", "sdxl/vae", required=False),
        ],
        samplers=list(SDXL_SAMPLERS),
        default_sampler=DEFAULT_SDXL_SAMPLER,
        schedulers=SDXL_SAMPLERS,
        defaults=_SDXL_DEFAULTS,
        caches=_SDXL_CACHES,
        v_pred_unsupported_samplers=SDXL_NO_V_PRED_SAMPLERS,
        v_pred_unsupported_schedules=SDXL_NO_V_PRED_SCHEDULES,
    ),
    "sdxl_split": ArchitectureInfo(
        id="sdxl_split",
        label="SDXL (Split)",
        folder="sdxl",
        lora_folder="sdxl/lora",
        default_steps=25,
        default_cfg=7.0,
        dimension_multiple=8,
        slots=[
            _slot("sdxl_split", "diffusion_model", "Diffusion Model (UNet)", "sdxl/unet"),
            _slot("sdxl_split", "text_encoder", "Text Encoder 1 (CLIP-L)", "sdxl/text_encoder"),
            _slot("sdxl_split", "text_encoder_2", "Text Encoder 2 (CLIP-G)", "sdxl/text_encoder_2"),
            _slot("sdxl_split", "vae", "VAE", "sdxl/vae"),
        ],
        samplers=list(SDXL_SAMPLERS),
        default_sampler=DEFAULT_SDXL_SAMPLER,
        schedulers=SDXL_SAMPLERS,
        defaults=_SDXL_DEFAULTS,
        caches=_SDXL_CACHES,
        v_pred_unsupported_samplers=SDXL_NO_V_PRED_SAMPLERS,
        v_pred_unsupported_schedules=SDXL_NO_V_PRED_SCHEDULES,
    ),
    "anima": _with_variants(
        [
            ArchitectureVariant(
                id="standard",
                label="Standard",
                default_steps=30,
                default_cfg=4.0,
                defaults=SamplingOptions(shift=3.0, a1111_prompt=True),
                caches=_ANIMA_CACHES,
                default_files={"diffusion_model": ["anima-aesthetic-v1.1.safetensors", "anima-base-v1.0.safetensors"]},
            ),
            ArchitectureVariant(
                id="turbo",
                label="Turbo",
                default_steps=8,
                default_cfg=1.0,
                default_sampler="Euler",
                defaults=SamplingOptions(shift=3.0, a1111_prompt=True),
                caches=_ANIMA_TURBO_CACHES,
                default_files={"diffusion_model": ["anima-turbo-v1.2.safetensors", "anima-turbo-v1.2b.safetensors"]},
            ),
        ],
        id="anima",
        label="Anima",
        folder="anima",
        lora_folder="anima/lora",
        dimension_multiple=16,
        slots=[
            _slot("anima", "diffusion_model", "Diffusion Model", "anima/transformer"),
            _slot("anima", "text_encoder", "Text Encoder (Qwen3-0.6B)", "anima/text_encoder"),
            _slot("anima", "vae", "VAE (Qwen-Image)", "anima/vae"),
        ],
        samplers=list(SHIFTED_FLOW_SAMPLERS),
        default_sampler="ER SDE",
        schedulers=SHIFTED_FLOW_SAMPLERS,
        negative_guides_below_one=True,
    ),
    "anima_3_8b": ArchitectureInfo(
        id="anima_3_8b",
        label="Anima 3.8B",
        folder="anima_3_8b",
        lora_folder="anima_3_8b/lora",
        default_steps=30,
        default_cfg=5.0,
        dimension_multiple=16,
        slots=[
            _slot("anima_3_8b", "diffusion_model", "Diffusion Model", "anima_3_8b/transformer"),
            _slot("anima_3_8b", "text_encoder", "Text Encoder (Qwen3-0.6B)", "anima/text_encoder"),
            _slot("anima_3_8b", "text_encoder_2", "Text Encoder 2 (Qwen3.5-4B)", "anima_3_8b/text_encoder_2"),
            _slot("anima_3_8b", "vae", "VAE (Qwen-Image)", "anima/vae"),
        ],
        samplers=list(ANIMA_3_8B_SAMPLERS),
        default_sampler="RES Multistep",
        schedulers=ANIMA_3_8B_SAMPLERS,
        defaults=SamplingOptions(shift=3.0, a1111_prompt=True),
        caches=_ANIMA_3_8B_CACHES,
        negative_guides_below_one=True,
    ),
    "moss_image": ArchitectureInfo(
        id="moss_image",
        label="MOSS-Image",
        folder="moss_image",
        lora_folder="moss_image/lora",
        default_steps=50,
        default_cfg=3.0,
        dimension_multiple=16,
        slots=[
            _slot("moss_image", "diffusion_model", "Diffusion Model", "moss_image/transformer"),
            _slot("moss_image", "text_encoder", "Text Encoder (Qwen3.5-9B)", "moss_image/text_encoder"),
            _slot("moss_image", "vae", "VAE (FLUX.2)", "moss_image/vae"),
        ],
        samplers=list(MOSS_IMAGE_SAMPLERS),
        default_sampler="Euler",
        schedulers=MOSS_IMAGE_SAMPLERS,
        defaults=SamplingOptions(
            shift=5.0,
            skip_layers=[22],
            slg_layers=[],
            slg_scale=0.0,
            skip_layer_start=0.0,
            skip_layer_stop=1.0,
        ),
        caches=_MOSS_CACHES,
        dit_layers=42,
        negative_guides_below_one=True,
    ),
    "krea2": _with_variants(
        # no shift option: the runner sets the shift each checkpoint was distilled / trained with
        [
            ArchitectureVariant(
                id="raw",
                label="Raw",
                default_steps=28,
                default_cfg=5.5,
                caches=_KREA2_CACHES,
            ),
            ArchitectureVariant(
                id="turbo",
                label="Turbo",
                default_steps=8,
                default_cfg=1.0,
                caches=_KREA2_TURBO_CACHES,
            ),
        ],
        id="krea2",
        label="Krea 2",
        folder="krea2",
        lora_folder="krea2/lora",
        dimension_multiple=16,
        slots=[
            _slot("krea2", "diffusion_model", "Diffusion Model", "krea2/transformer"),
            _slot("krea2", "text_encoder", "Text Encoder (Qwen3-VL-4B)", "krea2/text_encoder"),
            _slot("krea2", "vae", "VAE (Qwen-Image)", "krea2/vae"),
        ],
        samplers=list(SHIFTED_FLOW_SAMPLERS),
        default_sampler="Euler",
        schedulers=SHIFTED_FLOW_SAMPLERS,
    ),
    "z_image": _with_variants(
        [
            ArchitectureVariant(
                id="base",
                label="Base",
                default_steps=28,
                default_cfg=5.0,
                defaults=SamplingOptions(shift=6.0),
                caches=_Z_IMAGE_CACHES,
                default_files={"diffusion_model": ["z_image_bf16"]},
            ),
            ArchitectureVariant(
                id="turbo",
                label="Turbo",
                default_steps=8,
                default_cfg=1.0,
                defaults=SamplingOptions(shift=3.0),
                caches=_Z_IMAGE_TURBO_CACHES,
                default_files={"diffusion_model": ["z_image_turbo_fp32"]},
            ),
        ],
        id="z_image",
        label="Z-Image",
        folder="z_image",
        lora_folder="z_image/lora",
        dimension_multiple=16,
        slots=[
            _slot("z_image", "diffusion_model", "Diffusion Model", "z_image/transformer"),
            _slot("z_image", "text_encoder", "Text Encoder (Qwen3-4B)", "z_image/text_encoder"),
            _slot("z_image", "vae", "VAE (FLUX.1)", "z_image/vae"),
        ],
        samplers=list(SHIFTED_FLOW_SAMPLERS),
        default_sampler="Euler",
        schedulers=SHIFTED_FLOW_SAMPLERS,
    ),
}

SLOT_FOLDERS = sorted(
    {slot.folder for arch in ARCHITECTURES.values() for slot in arch.slots}
    | {arch.lora_folder for arch in ARCHITECTURES.values()}
)
GGUF_FOLDERS = {
    slot.folder
    for arch in ARCHITECTURES.values()
    for slot in arch.slots
    if slot.key.startswith(("diffusion_model", "text_encoder"))
} - {"sdxl/text_encoder", "sdxl/text_encoder_2"}


def slot_component(arch_id: ArchitectureId, slot_key: str) -> ComponentCode:
    """Compact component code for job status reporting."""
    if slot_key == "checkpoint":
        return "checkpoint"
    if slot_key == "vae":
        return "vae"
    if slot_key == "diffusion_model":
        return "unet" if arch_id == "sdxl_split" else "dit"
    if slot_key == "text_encoder_2":
        return "te2"
    if slot_key == "text_encoder":
        has_second = any(s.key == "text_encoder_2" for s in ARCHITECTURES[arch_id].slots)
        return "te1" if has_second else "te"
    raise KeyError(f"Unknown slot key: {slot_key}")


def resolve_variant(arch: ArchitectureInfo, variant: str | None) -> ArchitectureVariant | None:
    """Resolve an optional variant id against an architecture, defaulting to its first variant."""
    if not arch.variants:
        if variant is not None:
            raise ValueError(f"{arch.label} does not support variants")
        return None
    if variant is None:
        return arch.variants[0]
    found = next((v for v in arch.variants if v.id == variant), None)
    if found is None:
        allowed = ", ".join(v.id for v in arch.variants)
        raise ValueError(f"{arch.label} does not support variant '{variant}'; choose one of: {allowed}")
    return found


def find_default_source(
    architecture: ArchitectureId, slot_key: str, filename: str | None = None
) -> DefaultWeightSource | None:
    """Look up a registered default Hugging Face weight source for an architecture slot."""
    sources = DEFAULT_WEIGHT_SOURCES.get((architecture, slot_key), ())
    if not sources:
        return None
    if filename is None:
        return sources[0]
    return next((src for src in sources if src.filename == filename), None)
