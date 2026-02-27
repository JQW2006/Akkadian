from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from akkadian_mt.alignment import simple_sentence_align  # noqa: E402
from akkadian_mt.io import ensure_directories, find_downloaded_bundle  # noqa: E402
from akkadian_mt.settings import CompetitionPaths  # noqa: E402


def main() -> None:
    paths = CompetitionPaths.from_cwd()
    ensure_directories(paths)
    bundle_dir = find_downloaded_bundle(paths)
    if bundle_dir is None:
        raise FileNotFoundError("未找到原始数据，请先运行下载脚本。")

    train_path = bundle_dir / "train.csv"
    train_df = pd.read_csv(train_path)
    aligned_df = simple_sentence_align(train_df)
    output_path = paths.processed_dir / "train_sentence_aligned.csv"
    aligned_df.to_csv(output_path, index=False)

    original_rows = len(train_df)
    aligned_rows = len(aligned_df)
    expanded_ratio = aligned_rows / original_rows if original_rows else 0.0

    print(f"[ok] 已生成 {output_path}")
    print(f"[info] original_rows={original_rows}")
    print(f"[info] aligned_rows={aligned_rows}")
    print(f"[info] expansion_ratio={expanded_ratio:.3f}")
    print(aligned_df["alignment_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
