from __future__ import annotations

import os
from pathlib import Path


def configure_local_hf_cache(project_root: Path) -> Path:
    cache_root = project_root / ".hf_cache"
    hub_dir = cache_root / "hub"
    datasets_dir = cache_root / "datasets"
    assets_dir = cache_root / "assets"

    for path in (cache_root, hub_dir, datasets_dir, assets_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_dir)
    os.environ["HF_ASSETS_CACHE"] = str(assets_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hub_dir))
    return cache_root
