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
# Triton 3.9 warns when this is unset; adopt the 3.10 default (fusion off) now
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

# diffusers 0.43 always passes the deprecated local_dir_use_symlinks to hf_hub_download; nothing to fix on our side
warnings.filterwarnings("ignore", "The `local_dir_use_symlinks` argument is deprecated", UserWarning)
