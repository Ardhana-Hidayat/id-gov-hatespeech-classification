"""Measure IndoBERT inference time on the 1,952-row test set.

Simpan hasil ke `results/indobert_inference_benchmark.json` agar angka
inference di laporan dapat diverifikasi.

Contoh:
    python src/measure_indobert_inference.py --device cuda
    python src/measure_indobert_inference.py --device auto
"""

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 128
DEFAULT_CHECKPOINT = ROOT / "models" / "indobert_best.pt"
DEFAULT_OUTPUT = ROOT / "results" / "indobert_inference_benchmark.json"


class DS(Dataset):
    def __init__(self, texts, tok):
        self.enc = tok(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )

    def __len__(self):
        return self.enc["input_ids"].shape[0]

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def benchmark(model, loader, device: torch.device) -> float:
    batch = next(iter(loader))
    with torch.no_grad():
        model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
    if device.type == "cuda":
        torch.cuda.synchronize()

    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-data", type=Path, default=ROOT / "data" / "processed" / "test.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    test = pd.read_csv(args.test_data, keep_default_na=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = DS(test["text_clean_contextual"], tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    devices = []
    if args.device in ("auto", "cpu"):
        devices.append(torch.device("cpu"))
    if args.device in ("auto", "cuda") and torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA tidak tersedia.")

    rows = []
    for device in devices:
        model.to(device)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        elapsed = benchmark(model, loader, device)
        row = {
            "device": device.type,
            "device_name": (
                torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
            ),
            "samples": int(len(test)),
            "batch_size": args.batch_size,
            "inference_seconds": round(elapsed, 3),
            "ms_per_sample": round(elapsed / len(test) * 1000, 3),
            "includes_tokenization": False,
        }
        rows.append(row)
        print(
            f"{row['device']}: {row['inference_seconds']} s "
            f"({row['ms_per_sample']} ms/sample)"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": MODEL_NAME,
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(args.checkpoint),
        "test_data": str(args.test_data.relative_to(ROOT)),
        "test_samples": int(len(test)),
        "torch": torch.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Forward pass saja; tokenisasi dan pemuatan model tidak termasuk.",
        "benchmarks": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Tersimpan: {args.output}")


if __name__ == "__main__":
    main()
