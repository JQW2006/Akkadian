from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from akkadian_mt.io import ensure_directories  # noqa: E402
from akkadian_mt.settings import CompetitionPaths, RAW_BUNDLE_NAME  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载 Kaggle 比赛数据。")
    parser.add_argument(
        "--competition",
        default=RAW_BUNDLE_NAME,
        help="Kaggle competition slug。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使 zip 已存在也重新下载。",
    )
    return parser.parse_args()


def run_kaggle_download(competition: str, output_dir: Path, force: bool) -> None:
    zip_path = output_dir / f"{competition}.zip"
    if zip_path.exists() and not force:
        print(f"[skip] 已存在压缩包: {zip_path}")
        return

    cmd = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        competition,
        "-p",
        str(output_dir),
    ]
    print("[run]", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode == 0:
        print(result.stdout.strip())
        return

    stderr = result.stderr.strip() or result.stdout.strip()
    if "403" in stderr or "Forbidden" in stderr:
        raise RuntimeError(
            "Kaggle 返回 403 Forbidden。通常表示当前账号还没有在网页端接受比赛规则。"
            "请先打开比赛页面点击 Join Competition，再重新运行本脚本。"
        )
    raise RuntimeError(stderr)


def unzip_bundle(zip_path: Path, destination: Path) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f"未找到压缩包: {zip_path}")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(destination)
    print(f"[ok] 已解压到: {destination}")


def main() -> None:
    args = parse_args()
    paths = CompetitionPaths.from_cwd()
    ensure_directories(paths)
    run_kaggle_download(args.competition, paths.raw_dir, args.force)
    unzip_bundle(paths.raw_dir / f"{args.competition}.zip", paths.raw_bundle_dir)


if __name__ == "__main__":
    main()
