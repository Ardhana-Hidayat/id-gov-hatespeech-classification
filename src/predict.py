"""Prototipe triase human-in-the-loop untuk teks berbahasa Indonesia.

Model yang dipakai adalah baseline Logistic Regression + TF-IDF yang dilatih
ulang dari `data/processed/train.csv` (cepat, ±1 detik). Script ini bukan
penghapus konten otomatis: keputusan akhir tetap di tangan moderator.

Contoh:
    python src/predict.py "Dasar rezim ini bodoh, rakyat menderita!"
    python src/predict.py --json "Kritik kebijakan pendidikan harus disampaikan..."
    python src/predict.py --file contoh.txt
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_preprocessing import clean_lexical

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
SEED = 42
UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.60


def build_model() -> Pipeline:
    train = pd.read_csv(TRAIN_PATH, keep_default_na=False)
    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=10000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    model.fit(train["text_clean_lexical"], train["HS"].values)
    return model


def predict(model: Pipeline, text: str, threshold: float) -> dict[str, object]:
    cleaned = clean_lexical(text)
    probability = float(model.predict_proba([cleaned])[0, 1])
    label = "HS" if probability >= threshold else "Non-HS"
    uncertain = UNCERTAIN_LOW <= probability <= UNCERTAIN_HIGH
    return {
        "text": text,
        "text_clean_lexical": cleaned,
        "probability_hs": round(probability, 4),
        "label": label,
        "threshold": threshold,
        "needs_human_review": bool(label == "HS" or uncertain),
        "review_reason": (
            "model memprediksi HS"
            if label == "HS"
            else "probabilitas di zona abu-abu"
            if uncertain
            else "prediksi Non-HS cukup yakin"
        ),
    }


def read_inputs(args: argparse.Namespace) -> list[str]:
    if args.text:
        return list(args.text)
    if args.file:
        return [
            line.strip()
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    data = sys.stdin.read().strip()
    if not data:
        raise SystemExit("Masukkan teks sebagai argumen, lewat --file, atau stdin.")
    return [line.strip() for line in data.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*", help="Teks yang akan diklasifikasi.")
    parser.add_argument("--file", type=Path, help="File teks, satu dokumen per baris.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Ambang probabilitas HS (default: 0.50).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Cetak hasil sebagai JSON, bukan teks yang mudah dibaca.",
    )
    args = parser.parse_args()

    texts = read_inputs(args)
    model = build_model()
    results = [predict(model, text, args.threshold) for text in texts]

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    for index, result in enumerate(results, start=1):
        print(f"\n[{index}] {result['text']}")
        print(f"    label          : {result['label']}")
        print(f"    P(HS)          : {result['probability_hs']:.4f}")
        print(f"    threshold      : {result['threshold']:.2f}")
        print(f"    review manusia : {result['needs_human_review']}")
        print(f"    alasan         : {result['review_reason']}")


if __name__ == "__main__":
    main()
