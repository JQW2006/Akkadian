from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


RAW_BUNDLE_NAME = "deep-past-initiative-machine-translation"
EXPECTED_COMPETITION_FILES = (
    "OA_Lexicon_eBL.csv",
    "Sentences_Oare_FirstWord_LinNum.csv",
    "bibliography.csv",
    "eBL_Dictionary.csv",
    "publications.csv",
    "published_texts.csv",
    "resources.csv",
    "sample_submission.csv",
    "test.csv",
    "train.csv",
)


@dataclass(frozen=True)
class CompetitionPaths:
    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def raw_bundle_dir(self) -> Path:
        return self.raw_dir / RAW_BUNDLE_NAME

    @property
    def raw_zip_path(self) -> Path:
        return self.raw_dir / f"{RAW_BUNDLE_NAME}.zip"

    @property
    def manifest_path(self) -> Path:
        return self.interim_dir / "dataset_manifest.json"

    @property
    def eda_markdown_path(self) -> Path:
        return self.outputs_dir / "eda_report.md"

    @property
    def eda_json_path(self) -> Path:
        return self.outputs_dir / "eda_report.json"

    @classmethod
    def from_cwd(cls) -> "CompetitionPaths":
        return cls(root=Path.cwd())
