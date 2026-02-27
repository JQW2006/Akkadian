from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass
class TableProfile:
    rows: int
    columns: list[str]
    null_counts: dict[str, int]
    avg_text_length: dict[str, float]


def profile_table(path: Path) -> TableProfile:
    df = pd.read_csv(path)
    text_like = [col for col in df.columns if df[col].dtype == "object"]
    avg_text_length = {}
    for column in text_like:
        series = df[column].fillna("").astype(str)
        avg_text_length[column] = round(series.str.len().mean(), 2)

    return TableProfile(
        rows=len(df),
        columns=df.columns.tolist(),
        null_counts={col: int(df[col].isna().sum()) for col in df.columns},
        avg_text_length=avg_text_length,
    )


def to_dict(profile: TableProfile) -> dict:
    return asdict(profile)


def render_markdown_report(profiles: dict[str, dict]) -> str:
    lines = [
        "# EDA Report",
        "",
    ]
    for name, payload in profiles.items():
        lines.extend(
            [
                f"## {name}",
                "",
                f"- rows: {payload['rows']}",
                f"- columns: {', '.join(payload['columns'])}",
                "- null_counts:",
            ]
        )
        for column, value in payload["null_counts"].items():
            lines.append(f"  - {column}: {value}")
        if payload["avg_text_length"]:
            lines.append("- avg_text_length:")
            for column, value in payload["avg_text_length"].items():
                lines.append(f"  - {column}: {value}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
