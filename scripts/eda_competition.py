from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from akkadian_mt.eda import profile_table, render_markdown_report, to_dict  # noqa: E402
from akkadian_mt.io import ensure_directories, find_downloaded_bundle, write_json  # noqa: E402
from akkadian_mt.settings import CompetitionPaths  # noqa: E402


def main() -> None:
    paths = CompetitionPaths.from_cwd()
    ensure_directories(paths)

    bundle_dir = find_downloaded_bundle(paths)
    if bundle_dir is None:
        raise FileNotFoundError(
            "未找到原始比赛数据。请先下载并解压。"
        )

    profiles = {}
    for filename in ("train.csv", "test.csv", "sample_submission.csv"):
        csv_path = bundle_dir / filename
        if csv_path.exists():
            profiles[filename] = to_dict(profile_table(csv_path))

    write_json(profiles, paths.eda_json_path)
    paths.eda_markdown_path.write_text(
        render_markdown_report(profiles),
        encoding="utf-8",
    )
    print(f"[ok] 已输出 {paths.eda_json_path}")
    print(f"[ok] 已输出 {paths.eda_markdown_path}")


if __name__ == "__main__":
    main()
