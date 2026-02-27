from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .settings import CompetitionPaths, EXPECTED_COMPETITION_FILES


def ensure_directories(paths: CompetitionPaths) -> None:
    for path in (
        paths.raw_dir,
        paths.interim_dir,
        paths.processed_dir,
        paths.outputs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def find_downloaded_bundle(paths: CompetitionPaths) -> Path | None:
    if paths.raw_bundle_dir.exists():
        return paths.raw_bundle_dir

    candidate_dirs = [
        path for path in paths.raw_dir.iterdir() if path.is_dir()
    ] if paths.raw_dir.exists() else []

    for candidate in candidate_dirs:
        names = {item.name for item in candidate.iterdir() if item.is_file()}
        if {"train.csv", "test.csv", "sample_submission.csv"}.issubset(names):
            return candidate

    return None


def validate_bundle_dir(bundle_dir: Path) -> list[str]:
    existing = {path.name for path in bundle_dir.iterdir() if path.is_file()}
    return [name for name in EXPECTED_COMPETITION_FILES if name not in existing]
