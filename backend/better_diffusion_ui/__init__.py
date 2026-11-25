import os
from pathlib import Path

# data/ at the project root; the packaged layout is the same
DATA = Path(os.environ.get("BETTER_DIFFUSION_UI_DATA") or Path(__file__).resolve().parents[2] / "data")

# Download models to data/models instead of ~/.cache; must be set before importing huggingface_hub/diffusers
os.environ.setdefault("HF_HUB_CACHE", str(DATA / "models"))
