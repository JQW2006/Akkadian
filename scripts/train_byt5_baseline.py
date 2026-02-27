from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = ROOT / ".python_packages"
if LOCAL_PACKAGES.exists():
    sys.path.insert(0, str(LOCAL_PACKAGES))
sys.path.append(str(ROOT / "src"))

from akkadian_mt.hf_cache import configure_local_hf_cache  # noqa: E402

configure_local_hf_cache(ROOT)

import pandas as pd
import yaml
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from akkadian_mt.alignment import simple_sentence_align  # noqa: E402
from akkadian_mt.io import ensure_directories, find_downloaded_bundle, write_json  # noqa: E402
from akkadian_mt.normalization import normalize_training_text  # noqa: E402
from akkadian_mt.settings import CompetitionPaths  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 ByT5 baseline。")
    parser.add_argument(
        "--config",
        default="configs/byt5_small_baseline.yaml",
        help="配置文件路径。",
    )
    parser.add_argument(
        "--output-dir",
        default="models/byt5_small_baseline",
        help="模型输出目录。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只做数据和配置检查，不启动训练。",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_hf_dataset(df: pd.DataFrame, cfg: dict) -> tuple[Dataset, Dataset]:
    work_df = df.copy()
    work_df["transliteration"] = work_df["transliteration"].fillna("").map(normalize_training_text)
    work_df["translation"] = work_df["translation"].fillna("").astype(str).str.strip()
    work_df["input_text"] = cfg["text_prefix"] + work_df["transliteration"]
    work_df["target_text"] = work_df["translation"]

    train_df, valid_df = train_test_split(
        work_df[["input_text", "target_text"]],
        test_size=0.1,
        random_state=cfg["seed"],
        shuffle=True,
    )
    return Dataset.from_pandas(train_df.reset_index(drop=True)), Dataset.from_pandas(valid_df.reset_index(drop=True))


def tokenize_dataset(dataset: Dataset, tokenizer, max_source_length: int, max_target_length: int) -> Dataset:
    def preprocess(examples):
        model_inputs = tokenizer(
            examples["input_text"],
            max_length=max_source_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=examples["target_text"],
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(preprocess, batched=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    output_dir = Path(args.output_dir)
    cache_root = ROOT / ".hf_cache"

    paths = CompetitionPaths.from_cwd()
    ensure_directories(paths)
    bundle_dir = find_downloaded_bundle(paths)
    if bundle_dir is None:
        raise FileNotFoundError("未找到原始数据，请先运行下载脚本。")

    train_df = pd.read_csv(bundle_dir / "train.csv")
    if cfg.get("use_sentence_alignment", True):
        train_df = simple_sentence_align(train_df)

    train_ds, valid_ds = make_hf_dataset(train_df, cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokenized_train = tokenize_dataset(
        train_ds, tokenizer, cfg["max_source_length"], cfg["max_target_length"]
    )
    tokenized_valid = tokenize_dataset(
        valid_ds, tokenizer, cfg["max_source_length"], cfg["max_target_length"]
    )

    summary = {
        "model_name": cfg["model_name"],
        "train_rows": len(train_ds),
        "valid_rows": len(valid_ds),
        "output_dir": str(output_dir),
        "hf_cache_dir": str(cache_root),
        "dry_run": bool(args.dry_run),
    }
    write_json(summary, output_dir / "run_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.dry_run:
        print("[skip] dry-run 模式，不启动训练。")
        return

    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        weight_decay=cfg["weight_decay"],
        num_train_epochs=cfg["num_train_epochs"],
        label_smoothing_factor=cfg["label_smoothing_factor"],
        logging_steps=10,
        save_total_limit=2,
        report_to="none",
        bf16=False,
        fp16=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_valid,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


if __name__ == "__main__":
    main()
