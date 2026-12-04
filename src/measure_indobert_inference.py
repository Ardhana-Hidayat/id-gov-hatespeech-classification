"""Measure IndoBERT inference time on the 1,952-row test set."""

import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 128


class DS(Dataset):
    def __init__(self, texts, tok):
        self.enc = tok(
            list(texts), padding="max_length", truncation=True,
            max_length=MAX_LEN, return_tensors="pt",
        )

    def __len__(self):
        return self.enc["input_ids"].shape[0]

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
        }


def main():
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv", keep_default_na=False)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = DS(test["text_clean_contextual"], tok)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state = torch.load(ROOT / "models" / "indobert_best.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    # warm-up
    with torch.no_grad():
        batch = next(iter(loader))
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    elapsed = time.perf_counter() - t0
    print(f"CPU inference on 1952 rows: {elapsed:.2f}s ({elapsed/1952*1000:.2f} ms/sample)")

    if torch.cuda.is_available():
        model.to("cuda")
        loader_gpu = DataLoader(ds, batch_size=32, shuffle=False)
        with torch.no_grad():
            batch = next(iter(loader_gpu))
            model(
                input_ids=batch["input_ids"].to("cuda"),
                attention_mask=batch["attention_mask"].to("cuda"),
            )
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for batch in loader_gpu:
                model(
                    input_ids=batch["input_ids"].to("cuda"),
                    attention_mask=batch["attention_mask"].to("cuda"),
                )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        print(f"GPU inference on 1952 rows: {elapsed:.3f}s ({elapsed/1952*1000:.3f} ms/sample)")


if __name__ == "__main__":
    main()
