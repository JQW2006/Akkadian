from __future__ import annotations

import math

import evaluate


def competition_metric(predictions: list[str], references: list[str]) -> dict[str, float]:
    metric_chrf = evaluate.load("chrf")
    metric_bleu = evaluate.load("sacrebleu")

    chrf = metric_chrf.compute(
        predictions=predictions,
        references=references,
    )["score"]
    bleu = metric_bleu.compute(
        predictions=predictions,
        references=[[value] for value in references],
    )["score"]
    geo_mean = math.sqrt(chrf * bleu) if chrf > 0 and bleu > 0 else 0.0
    return {
        "chrf": float(chrf),
        "bleu": float(bleu),
        "geo_mean": float(geo_mean),
    }
