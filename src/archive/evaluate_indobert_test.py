"""One-shot final evaluation of fine-tuned IndoBERT on the sealed test set.

Reproduces the selected configuration from 05_tuning_indobert_dl.ipynb
(lr=3e-5, 4 epochs, weighted cross-entropy, warmup, gradient clipping),
keeps the best validation checkpoint, then evaluates it once on test.csv.

Run from the repository root with the project virtual environment:

    python src/evaluate_indobert_test.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

SEED = 42
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 4
LR = 3e-5

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.cuda.manual_seed_all(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HateSpeechDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.encodings = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": float(threshold),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "precision_hs": round(float(precision_score(y_true, preds)), 4),
        "recall_hs": round(float(recall_score(y_true, preds)), 4),
        "f1_hs": round(float(f1_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }


def main():
    train_df = pd.read_csv(DATA_DIR / "train.csv", keep_default_na=False)
    val_df = pd.read_csv(DATA_DIR / "val.csv", keep_default_na=False)
    test_df = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = HateSpeechDataset(
        train_df["text_clean_contextual"], train_df["HS"].values, tokenizer
    )
    val_ds = HateSpeechDataset(
        val_df["text_clean_contextual"], val_df["HS"].values, tokenizer
    )
    test_ds = HateSpeechDataset(
        test_df["text_clean_contextual"], test_df["HS"].values, tokenizer
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=train_df["HS"].values
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"Device: {device} | class weights: {class_weights}")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_f1 = -1.0
    best_state = None
    best_val_probs = None
    t_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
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
            tr_loss += loss.item() * len(labels)

        avg_tr_loss = tr_loss / len(train_df)

        model.eval()
        va_loss = 0.0
        va_probs, va_preds = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels)
                va_loss += loss.item() * len(labels)
                probs = torch.softmax(outputs.logits, dim=1)[:, 1]
                va_probs.extend(probs.float().cpu().tolist())
                va_preds.extend(outputs.logits.argmax(dim=1).cpu().tolist())

        avg_va_loss = va_loss / len(val_df)
        y_val = val_df["HS"].values
        va_f1 = f1_score(y_val, va_preds, average="macro")
        va_prec = precision_score(y_val, va_preds)
        va_rec = recall_score(y_val, va_preds)
        va_auc = roc_auc_score(y_val, va_probs)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(avg_tr_loss), 4),
                "val_loss": round(float(avg_va_loss), 4),
                "val_macro_f1": round(float(va_f1), 4),
                "val_precision_hs": round(float(va_prec), 4),
                "val_recall_hs": round(float(va_rec), 4),
                "val_roc_auc": round(float(va_auc), 4),
            }
        )
        print(
            f"Epoch {epoch}/{EPOCHS} | train_loss={avg_tr_loss:.4f} | "
            f"val_loss={avg_va_loss:.4f} | val_macro_f1={va_f1:.4f} | "
            f"val_prec_hs={va_prec:.4f} | val_auc={va_auc:.4f}",
            flush=True,
        )

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_val_probs = np.array(va_probs)
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_start
    print(f"Training finished in {train_seconds:.1f}s; best val macro F1={best_f1:.4f}")

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    def predict(loader):
        probs = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs.extend(
                    torch.softmax(outputs.logits, dim=1)[:, 1].float().cpu().tolist()
                )
        return np.array(probs)

    val_probs = predict(val_loader)
    test_probs = predict(test_loader)

    y_val = val_df["HS"].values
    y_test = test_df["HS"].values

    # Threshold policy is chosen on validation only, then applied to test once.
    threshold_rows = []
    for tau in np.arange(0.40, 0.66, 0.05):
        m = compute_metrics(y_val, val_probs, float(tau))
        threshold_rows.append(
            {
                "threshold": round(float(tau), 2),
                "macro_f1": m["macro_f1"],
                "precision_hs": m["precision_hs"],
                "recall_hs": m["recall_hs"],
                "f1_hs": m["f1_hs"],
            }
        )
    # Ethical operating point: highest recall among thresholds reaching precision >= 0.85.
    eligible = [r for r in threshold_rows if r["precision_hs"] >= 0.85]
    selected = max(eligible, key=lambda r: r["recall_hs"]) if eligible else threshold_rows[0]

    summary = {
        "model_name": "Deep Learning: IndoBERT (indobenchmark/indobert-base-p1)",
        "best_lr": LR,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "max_len": MAX_LEN,
        "device": str(device),
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "trainable_params": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "training_seconds": round(float(train_seconds), 2),
        "history": history,
        "val": compute_metrics(y_val, val_probs, 0.5),
        "test": compute_metrics(y_test, test_probs, 0.5),
        "threshold_scan_val": threshold_rows,
        "selected_threshold_from_val": selected,
        "test_at_selected_threshold": compute_metrics(
            y_test, test_probs, selected["threshold"]
        ),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "final_test_metrics_indobert.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pred_df = test_df[["Tweet", "HS", "is_gov"]].copy()
    pred_df["prob_hs"] = test_probs
    pred_df["pred_hs"] = (test_probs >= 0.5).astype(int)
    pred_df.to_csv(
        RESULTS_DIR / "indobert_test_predictions.csv", index=False, encoding="utf-8"
    )

    torch.save(best_state, MODELS_DIR / "indobert_best.pt")
    print(json.dumps(summary, indent=2))
    print("Saved final_test_metrics_indobert.json and indobert_test_predictions.csv")


if __name__ == "__main__":
    main()
