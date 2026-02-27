from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from akkadian_mt.io import (  # noqa: E402
    ensure_directories,
    find_downloaded_bundle,
    validate_bundle_dir,
    write_json,
)
from akkadian_mt.normalization import normalize_training_text  # noqa: E402
from akkadian_mt.settings import CompetitionPaths  # noqa: E402


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    if "transliteration" in normalized.columns:
        normalized["transliteration_normalized"] = normalized["transliteration"].fillna("").map(
            normalize_training_text
        )
    if "translation" in normalized.columns:
        normalized["translation_clean"] = normalized["translation"].fillna("").astype(str).str.strip()
    return normalized


def main() -> None:
    paths = CompetitionPaths.from_cwd()
    ensure_directories(paths)

    bundle_dir = find_downloaded_bundle(paths)
    if bundle_dir is None:
        raise FileNotFoundError(
            "未找到已下载数据。请先运行 python scripts/download_data.py。"
        )

    missing = validate_bundle_dir(bundle_dir)
    if missing:
        print("[warn] 缺少部分比赛文件:")
        for name in missing:
            print(" -", name)

    manifest: dict[str, dict] = {"bundle_dir": {"path": str(bundle_dir)}}
    for filename in ("train.csv", "test.csv", "sample_submission.csv"):
        csv_path = bundle_dir / filename
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        normalized = normalize_dataframe(df)
        output_path = paths.interim_dir / filename
        normalized.to_csv(output_path, index=False)
        manifest[filename] = {
            "rows": int(len(df)),
            "columns": df.columns.tolist(),
            "prepared_path": str(output_path),
        }
        print(f"[ok] 已生成 {output_path}")

    write_json(manifest, paths.manifest_path)
    print(f"[ok] manifest 已写入 {paths.manifest_path}")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
