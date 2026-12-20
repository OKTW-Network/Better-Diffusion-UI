import os
import warnings
from pathlib import Path

# data/ at the project root; the packaged layout is the same
DATA = Path(os.environ.get("BETTER_DIFFUSION_UI_DATA") or Path(__file__).resolve().parents[2] / "data")
MODELS = DATA / "models"

# Keep any Hugging Face cache outside data/models so only user component safetensors and configs live there
os.environ.setdefault("HF_HUB_CACHE", str(DATA / ".hf_cache"))
# Without Developer Mode, Windows can't symlink; the cache then copies files, which only costs space across revisions
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# AMD's Windows wheels ship no MIOpen system DB or lgbm_pcfg model; MIOpen does its own Find and caches results in
# the user DB (~/.miopen), so turn off both lookups instead of letting them fail with a warning every run
os.environ.setdefault("MIOPEN_DEBUG_DISABLE_SYSTEM_DB", "1")
os.environ.setdefault("MIOPEN_DEBUG_LGBM_PCFG", "0")
# The Windows HIP runtime keeps freed memory for reuse (~2 GB on a 16 GB card), including blocks Windows moved to shared
# memory while VRAM was full; after offloading the text encoder, the DiT reuses them and runs ~4x slower. PyTorch's
# caching allocator already reuses memory, so turn this cache off.
os.environ.setdefault("GPU_MAX_RESOURCE_CACHE_SIZE", "0")
# HIP maps every stream onto 4 hardware queues by default; once offload, preview and PyTorch's pooled streams outnumber
# them, the offload copy stream can share a queue with work waiting on the denoiser and stop overlapping with it
os.environ.setdefault("GPU_MAX_HW_QUEUES", "8")
# One denoising step can overfill CUDA's default launch queue, which makes the CPU busy-wait; 4x is the maximum
os.environ.setdefault("CUDA_SCALE_LAUNCH_QUEUES", "4x")
# TunableOp benchmarks every candidate kernel of each GEMM; PyTorch's default limits (0 warmup iterations, 100 tuning
# iterations, 30 ms) make the first image too slow
os.environ.setdefault("PYTORCH_TUNABLEOP_MAX_WARMUP_ITERATIONS", "1")
os.environ.setdefault("PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS", "10")
os.environ.setdefault("PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS", "30")
# Verbose level 2 logs GEMM tuning start/finish without logging cache hits (level 3 writes every hit to the open file);
# PyTorch caches both env vars on the first TunableOp log call, so set them before importing torch.
os.environ.setdefault("PYTORCH_TUNABLEOP_VERBOSE", "2")
if "PYTORCH_TUNABLEOP_VERBOSE_FILENAME" not in os.environ:
    from . import tunable_log

    os.environ["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"] = str(tunable_log.default_log_path(DATA))
# Under WSL2, Intel's driver caps each allocation at 1 GiB, below MOSS-Image's 1.9 GiB text embedding, so it runs out of
# memory in every offload mode; use the 4 GiB limit Windows has. The driver ignores the override without the first key.
if os.path.exists("/dev/dxg"):
    os.environ.setdefault("NEOReadDebugKeys", "1")
    os.environ.setdefault("NEO_OverrideMaxMemAllocSizeMb", "4095")
# Triton 3.9 warns when this is unset; adopt the 3.10 default (fusion off) now
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

# diffusers 0.43 always passes the deprecated local_dir_use_symlinks to hf_hub_download; nothing to fix on our side
warnings.filterwarnings("ignore", "The `local_dir_use_symlinks` argument is deprecated", UserWarning)
