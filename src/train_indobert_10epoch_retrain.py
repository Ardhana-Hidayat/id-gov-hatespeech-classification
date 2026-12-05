"""Retrain the selected IndoBERT 10-epoch configuration on train/validation only."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import transformers
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-data",
        type=Path,
        default=ROOT / "data" / "processed" / "train.csv",
    )
    parser.add_argument(
        "--validation-data",
        type=Path,
        default=ROOT / "data" / "processed" / "val.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "models" / "indobert_10epoch_retrain.pt",
        help="Best validation checkpoint; overwritten atomically when validation Macro F1 improves.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=ROOT / "results" / "dl_indobert_10epoch_retrain_val_metrics.json",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


class HateSpeechDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][index],
            "attention_mask": self.encodings["attention_mask"][index],
            "labels": self.labels[index],
        }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)
    os.replace(temporary_path, path)


def save_checkpoint(path: Path, state_dict: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state_dict, temporary_path)
    os.replace(temporary_path, path)


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray) -> dict:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "evaluation_threshold": 0.5,
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "precision_hs": float(precision_score(labels, predictions, zero_division=0)),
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


def build_summary(
    *,
    args: argparse.Namespace,
    device: torch.device,
    train_samples: int,
    val_samples: int,
    total_params: int,
    trainable_params: int,
    history: list[dict],
    best_epoch: int,
    best_f1: float,
    best_probs: np.ndarray,
    best_preds: np.ndarray,
    labels: np.ndarray,
    training_seconds: float,
    completed: bool,
) -> dict:
    metrics = compute_metrics(labels, best_probs, best_preds)
    checkpoint_path = str(args.checkpoint.resolve())
    return {
        "model_name": f"Deep Learning: IndoBERT ({MODEL_NAME})",
        "run_label": "IndoBERT 10-epoch rerun (selected lr only)",
        "run_status": "completed" if completed else "best_so_far",
        "best_lr": float(args.lr),
        "epochs_run": int(args.epochs),
        "best_epoch": int(best_epoch),
        "batch_size": int(args.batch_size),
        "max_length": int(args.max_length),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "train_samples": int(train_samples),
        "val_samples": int(val_samples),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "macro_f1": metrics["macro_f1"],
        "precision_hs": metrics["precision_hs"],
        "recall_hs": metrics["recall_hs"],
        "f1_hs": metrics["f1_hs"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
        "training_seconds": float(round(training_seconds, 2)),
        "history": history,
        "candidate_runs": [
            {
                "lr": float(args.lr),
                "epochs_run": int(args.epochs),
                "best_epoch": int(best_epoch),
                "best_val_macro_f1": float(round(best_f1, 4)),
                "training_seconds": float(round(training_seconds, 2)),
                "history": history,
            }
        ],
        "checkpoint_path": checkpoint_path,
        "source_run_note": (
            "Rerun of the selected lr=2e-5 configuration after the original "
            "10-epoch checkpoint could not be located. The original run is "
            "recorded separately in results/dl_indobert_10epoch_val_metrics.json."
        ),
        "test_set_used": False,
    }


def main() -> None:
    args = parse_args()
    for path in (args.train_data, args.validation_data):
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    train_frame = pd.read_csv(args.train_data, keep_default_na=False)
    validation_frame = pd.read_csv(args.validation_data, keep_default_na=False)
    required_columns = {"text_clean_contextual", "HS"}
    for name, frame in (("train", train_frame), ("validation", validation_frame)):
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} data is missing columns: {sorted(missing)}")

    train_labels = train_frame["HS"].to_numpy(dtype=np.int64)
    validation_labels = validation_frame["HS"].to_numpy(dtype=np.int64)
    for name, labels in (("train", train_labels), ("validation", validation_labels)):
        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"{name} labels must contain only 0 (Non-HS) and 1 (HS).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__} | Transformers: {transformers.__version__}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model_config = AutoConfig.from_pretrained(MODEL_NAME)
    model_config.num_labels = 2
    model_config.label2id = {"Non-HS": 0, "HS": 1}
    model_config.id2label = {0: "Non-HS", 1: "HS"}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        config=model_config,
    ).to(device)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(f"Total parameters: {total_params:,} | Trainable: {trainable_params:,}")

    train_dataset = HateSpeechDataset(
        train_frame["text_clean_contextual"],
        train_labels,
        tokenizer,
        args.max_length,
    )
    validation_dataset = HateSpeechDataset(
        validation_frame["text_clean_contextual"],
        validation_labels,
        tokenizer,
        args.max_length,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=train_labels,
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float, device=device)
    print(f"Class weights (train only): Non-HS={class_weights[0]:.4f}, HS={class_weights[1]:.4f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_epoch = 0
    best_probs = np.asarray([], dtype=np.float64)
    best_preds = np.asarray([], dtype=np.int64)
    history: list[dict] = []
    started_at = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item() * len(labels)

        average_train_loss = train_loss / len(train_frame)

        model.eval()
        validation_loss = 0.0
        validation_probs: list[float] = []
        validation_preds: list[int] = []
        with torch.no_grad():
            for batch in validation_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels)
                validation_loss += loss.item() * len(labels)
                probabilities = torch.softmax(outputs.logits, dim=1)[:, 1]
                validation_probs.extend(probabilities.cpu().tolist())
                validation_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())

        average_validation_loss = validation_loss / len(validation_frame)
        epoch_probs = np.asarray(validation_probs, dtype=np.float64)
        epoch_preds = np.asarray(validation_preds, dtype=np.int64)
        epoch_macro_f1 = float(f1_score(validation_labels, epoch_preds, average="macro"))
        epoch_precision_hs = float(precision_score(validation_labels, epoch_preds, zero_division=0))
        epoch_recall_hs = float(recall_score(validation_labels, epoch_preds, zero_division=0))
        epoch_roc_auc = float(roc_auc_score(validation_labels, epoch_probs))

        history.append(
            {
                "epoch": int(epoch),
                "train_loss": float(average_train_loss),
                "val_loss": float(average_validation_loss),
                "val_macro_f1": epoch_macro_f1,
                "val_prec_hs": epoch_precision_hs,
                "val_rec_hs": epoch_recall_hs,
                "val_roc_auc": epoch_roc_auc,
            }
        )
        print(
            f"[lr={args.lr:g}] Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {average_train_loss:.4f} | Val Loss: {average_validation_loss:.4f} | "
            f"Macro F1: {epoch_macro_f1:.4f} | Prec HS: {epoch_precision_hs:.4f} | "
            f"Rec HS: {epoch_recall_hs:.4f} | AUC: {epoch_roc_auc:.4f}",
            flush=True,
        )

        if epoch_macro_f1 > best_f1:
            best_f1 = epoch_macro_f1
            best_epoch = epoch
            best_probs = epoch_probs.copy()
            best_preds = epoch_preds.copy()
            state_dict = {
                name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            }
            save_checkpoint(args.checkpoint, state_dict)
            del state_dict
            elapsed = time.perf_counter() - started_at
            write_json(
                args.metrics,
                build_summary(
                    args=args,
                    device=device,
                    train_samples=len(train_frame),
                    val_samples=len(validation_frame),
                    total_params=total_params,
                    trainable_params=trainable_params,
                    history=history,
                    best_epoch=best_epoch,
                    best_f1=best_f1,
                    best_probs=best_probs,
                    best_preds=best_preds,
                    labels=validation_labels,
                    training_seconds=elapsed,
                    completed=False,
                ),
            )
            print(
                f"  Saved best checkpoint (epoch {best_epoch}, Macro F1 {best_f1:.4f}) "
                f"to {args.checkpoint}",
                flush=True,
            )

    training_seconds = time.perf_counter() - started_at
    summary = build_summary(
        args=args,
        device=device,
        train_samples=len(train_frame),
        val_samples=len(validation_frame),
        total_params=total_params,
        trainable_params=trainable_params,
        history=history,
        best_epoch=best_epoch,
        best_f1=best_f1,
        best_probs=best_probs,
        best_preds=best_preds,
        labels=validation_labels,
        training_seconds=training_seconds,
        completed=True,
    )
    write_json(args.metrics, summary)

    print(f"Best epoch: {best_epoch} | Best validation Macro F1: {best_f1:.4f}")
    print(f"Metrics: {args.metrics.resolve()}")
    print(f"Checkpoint: {args.checkpoint.resolve()}")
    print(f"Training seconds: {training_seconds:.2f}")
    print(f"Test set used: {summary['test_set_used']}")


if __name__ == "__main__":
    main()
