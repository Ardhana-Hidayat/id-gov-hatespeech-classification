"""Evaluate the selected IndoBERT checkpoint and choose a threshold on validation only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128
PRECISION_TARGET = 0.85


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "models" / "indobert.pt",
        help="Path to the state_dict for the selected checkpoint.",
    )
    parser.add_argument(
        "--validation-data",
        type=Path,
        default=ROOT / "data" / "processed" / "val.csv",
        help="Validation CSV used for the selected run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "indobert_10epoch_threshold_validation.json",
        help="Path for aggregate validation threshold results.",
    )
    parser.add_argument(
        "--run-label",
        default="IndoBERT validation threshold",
        help="Human-readable label stored in the output JSON.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.validation_data.is_file():
        raise FileNotFoundError(f"Validation data not found: {args.validation_data}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    validation = pd.read_csv(args.validation_data, keep_default_na=False)
    required_columns = {"text_clean_contextual", "HS"}
    missing_columns = required_columns.difference(validation.columns)
    if missing_columns:
        raise ValueError(f"Validation data is missing columns: {sorted(missing_columns)}")

    labels = validation["HS"].to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Validation labels must contain only 0 (Non-HS) and 1 (HS).")
    texts = validation["text_clean_contextual"].astype(str).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_labels = 2
    config.label2id = {"Non-HS": 0, "HS": 1}
    config.id2label = {0: "Non-HS", 1: "HS"}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    with torch.device("meta"):
        model = AutoModelForSequenceClassification.from_config(config)
    state_dict = torch.load(
        args.checkpoint,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True, assign=True)
    for module in model.modules():
        for buffer_name, buffer in module._buffers.items():
            if buffer is None or not buffer.is_meta:
                continue
            if buffer_name == "position_ids":
                module._buffers[buffer_name] = torch.arange(
                    config.max_position_embeddings,
                    dtype=buffer.dtype,
                ).expand(buffer.shape).clone()
            elif buffer_name == "token_type_ids":
                module._buffers[buffer_name] = torch.zeros(
                    buffer.shape,
                    dtype=buffer.dtype,
                )
            else:
                raise RuntimeError(
                    f"Cannot initialize non-persistent meta buffer {buffer_name!r}."
                )
    model.to(device)
    model.eval()

    probabilities: list[float] = []
    with torch.inference_mode():
        for offset in range(0, len(texts), args.batch_size):
            batch = tokenizer(
                texts[offset : offset + args.batch_size],
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())

    probability_array = np.asarray(probabilities, dtype=np.float64)
    thresholds = np.unique(np.concatenate(([0.0], probability_array)))
    threshold_rows = []
    for threshold in thresholds:
        predictions = (probability_array >= threshold).astype(np.int64)
        cm = confusion_matrix(labels, predictions, labels=[0, 1])
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "macro_f1": float(f1_score(labels, predictions, average="macro")),
                "precision_hs": float(
                    precision_score(labels, predictions, zero_division=0)
                ),
                "recall_hs": float(recall_score(labels, predictions, zero_division=0)),
                "confusion_matrix": {
                    "tn": int(cm[0, 0]),
                    "fp": int(cm[0, 1]),
                    "fn": int(cm[1, 0]),
                    "tp": int(cm[1, 1]),
                },
            }
        )

    eligible = [
        row
        for row in threshold_rows
        if row["precision_hs"] >= PRECISION_TARGET
    ]
    selected = (
        max(
            eligible,
            key=lambda row: (
                row["recall_hs"],
                row["precision_hs"],
                row["threshold"],
            ),
        )
        if eligible
        else None
    )

    result = {
        "model_name": MODEL_NAME,
        "run_label": args.run_label,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "validation_data": str(args.validation_data.resolve()),
        "validation_data_sha256": sha256_file(args.validation_data),
        "validation_samples": int(len(labels)),
        "positive_label": "HS (1)",
        "device": str(device),
        "threshold_selection_rule": (
            "Maximize HS recall subject to HS precision >= 0.85; ties are broken "
            "by higher precision, then higher threshold."
        ),
        "precision_hs_minimum": PRECISION_TARGET,
        "threshold_candidates_tested": int(len(threshold_rows)),
        "selected_threshold": selected,
        "target_met": selected is not None,
        "threshold_grid": threshold_rows,
        "test_set_used": False,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)

    print(f"Device: {device}")
    print(f"Validation samples: {len(labels)}")
    print(f"Threshold candidates tested: {len(threshold_rows)}")
    if selected is None:
        print(
            "No threshold met the minimum HS precision of "
            f"{PRECISION_TARGET:.2f}."
        )
    else:
        print(
            f"Selected threshold: {selected['threshold']:.8f} | "
            f"Precision HS: {selected['precision_hs']:.4f} | "
            f"Recall HS: {selected['recall_hs']:.4f} | "
            f"Macro F1: {selected['macro_f1']:.4f}"
        )
        print(f"Confusion matrix: {selected['confusion_matrix']}")
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
