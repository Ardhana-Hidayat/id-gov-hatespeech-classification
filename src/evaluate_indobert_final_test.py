"""Evaluate the frozen 10-epoch rerun checkpoint once on the test set.

The decision threshold must come from the separate validation threshold artifact.
This script does not train or tune on the test data.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "models" / "indobert.pt",
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=ROOT / "data" / "processed" / "test.csv",
    )
    parser.add_argument(
        "--threshold-results",
        type=Path,
        default=ROOT / "results" / "indobert_10epoch_threshold_validation.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "indobert_10epoch_retrain_test_metrics.json",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "precision_hs": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall_hs": float(recall_score(labels, predictions, zero_division=0)),
        "f1_hs": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        },
    }


def initialize_meta_buffers(model: torch.nn.Module, config: object) -> None:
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


def main() -> None:
    args = parse_args()
    for input_path in (
        args.checkpoint,
        args.test_data,
        args.threshold_results,
    ):
        if not input_path.is_file():
            raise FileNotFoundError(f"Required input not found: {input_path}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    checkpoint_hash = sha256_file(args.checkpoint)
    test_hash = sha256_file(args.test_data)
    with args.threshold_results.open(encoding="utf-8") as threshold_file:
        threshold_data = json.load(threshold_file)
    expected_checkpoint_hash = threshold_data.get("checkpoint_sha256")
    if checkpoint_hash != expected_checkpoint_hash:
        raise ValueError(
            "Checkpoint SHA-256 does not match the checkpoint used to choose "
            "the validation threshold."
        )
    if not threshold_data.get("target_met"):
        raise ValueError("Validation threshold artifact does not meet its precision target.")
    if threshold_data.get("test_set_used") is not False:
        raise ValueError("Threshold artifact does not certify validation-only selection.")

    selected = threshold_data.get("selected_threshold")
    if not isinstance(selected, dict) or "threshold" not in selected:
        raise ValueError("Validation threshold artifact has no selected threshold.")
    selected_threshold = float(selected["threshold"])
    threshold_precision_min = float(threshold_data["precision_hs_minimum"])
    if float(selected["precision_hs"]) < threshold_precision_min:
        raise ValueError("Selected validation threshold does not meet its precision target.")

    test_frame = pd.read_csv(args.test_data, keep_default_na=False)
    required_columns = {"text_clean_contextual", "HS"}
    missing_columns = required_columns.difference(test_frame.columns)
    if missing_columns:
        raise ValueError(f"Test data is missing columns: {sorted(missing_columns)}")
    labels = test_frame["HS"].to_numpy(dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Test labels must contain only 0 (Non-HS) and 1 (HS).")
    texts = test_frame["text_clean_contextual"].astype(str).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)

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
    initialize_meta_buffers(model, config)
    model.to(device)
    model.eval()

    batch_size = args.batch_size if device.type == "cuda" else min(args.batch_size, 4)
    probabilities: list[float] = []
    started_at = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[offset : offset + batch_size],
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    inference_seconds = time.perf_counter() - started_at
    probability_array = np.asarray(probabilities, dtype=np.float64)

    result = {
        "model_name": MODEL_NAME,
        "run_label": "IndoBERT 10-epoch rerun, selected lr=2e-5, best epoch 8",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "threshold_validation_artifact": str(args.threshold_results.resolve()),
        "validation_threshold": selected_threshold,
        "validation_precision_hs_minimum": threshold_precision_min,
        "test_data": str(args.test_data.resolve()),
        "test_data_sha256": test_hash,
        "test_samples": int(len(labels)),
        "device": str(device),
        "inference_seconds": round(inference_seconds, 2),
        "test_set_evaluated": True,
        "test_used_for_threshold_selection": False,
        "test_previously_seen_for_historical_4epoch_checkpoint": True,
        "interpretation_caveat": (
            "The same test set was previously evaluated for a separate historical "
            "4-epoch checkpoint. These metrics are a one-time descriptive evaluation "
            "of the 10-epoch rerun, not an untouched independent holdout estimate."
        ),
        "metrics_at_default_threshold_0_5": compute_metrics(
            labels, probability_array, 0.5
        ),
        "metrics_at_validation_selected_threshold": compute_metrics(
            labels, probability_array, selected_threshold
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)

    print(f"Device: {device}")
    print(f"Checkpoint SHA-256: {checkpoint_hash}")
    print(f"Test samples: {len(labels)}")
    print(f"Validation-selected threshold: {selected_threshold:.8f}")
    print(f"Metrics at 0.50: {result['metrics_at_default_threshold_0_5']}")
    print(
        "Metrics at validation-selected threshold: "
        f"{result['metrics_at_validation_selected_threshold']}"
    )
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
