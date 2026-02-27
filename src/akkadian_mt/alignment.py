from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AlignmentConfig:
    min_src_chars: int = 4
    min_tgt_chars: int = 4
    allow_fallback_document_pair: bool = True


def split_source_document(text: str) -> list[str]:
    value = "" if pd.isna(text) else str(text)
    parts = [segment.strip() for segment in re.split(r"\n+", value) if segment.strip()]
    if len(parts) <= 1:
        parts = [segment.strip() for segment in re.split(r"\s*;\s*", value) if segment.strip()]
    return parts if parts else [value.strip()]


def split_target_document(text: str) -> list[str]:
    value = "" if pd.isna(text) else str(text)
    parts = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", value) if segment.strip()]
    return parts if parts else [value.strip()]


def simple_sentence_align(train_df: pd.DataFrame, config: AlignmentConfig | None = None) -> pd.DataFrame:
    cfg = config or AlignmentConfig()
    aligned_rows: list[dict[str, str | int]] = []

    for row in train_df.itertuples(index=False):
        src_segments = split_source_document(row.transliteration)
        tgt_segments = split_target_document(row.translation)

        if len(src_segments) > 1 and len(src_segments) == len(tgt_segments):
            for src, tgt in zip(src_segments, tgt_segments):
                if len(src) >= cfg.min_src_chars and len(tgt) >= cfg.min_tgt_chars:
                    aligned_rows.append(
                        {
                            "oare_id": row.oare_id,
                            "transliteration": src,
                            "translation": tgt,
                            "alignment_type": "line_to_sentence",
                        }
                    )
            continue

        if cfg.allow_fallback_document_pair:
            aligned_rows.append(
                {
                    "oare_id": row.oare_id,
                    "transliteration": str(row.transliteration),
                    "translation": str(row.translation),
                    "alignment_type": "document_fallback",
                }
            )

    return pd.DataFrame(aligned_rows)
