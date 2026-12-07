"""Prapemrosesan teks yang dipakai ulang oleh CLI inferensi.

Aturan mengikuti `notebooks/02_data_preparation.ipynb`:
- `text_clean_contextual`: entities/hex/simbol dibuang, lowercase, slang
  dinormalisasi, stopword dipertahankan.
- `text_clean_lexical`: sama, lalu stopword Sastrawi dibuang kecuali kata
  negasi penting.
"""

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RE_ENTITY = re.compile(r"\b(?:user|url|rt)\b", flags=re.I)
RE_HEX = re.compile(r"\\x[0-9a-fA-F]{2}")
RE_SIMBOL = re.compile(r"[^A-Za-z\s]+")
RE_SPASI = re.compile(r"\s+")
NEGASI = {"tidak", "bukan", "jangan", "belum", "tak", "tiada", "tanpa"}


def basic_clean(text: str) -> str:
    """Buang token anonim/hex/simbol dan lowercase. Stopword belum dibuang."""
    cleaned = RE_ENTITY.sub(" ", str(text))
    cleaned = RE_HEX.sub(" ", cleaned)
    cleaned = RE_SIMBOL.sub(" ", cleaned)
    return RE_SPASI.sub(" ", cleaned).strip().lower()


@lru_cache(maxsize=1)
def load_slang() -> dict[str, str]:
    kamus = pd.read_csv(
        RAW_DIR / "new_kamusalay.csv",
        encoding="latin1",
        header=None,
        names=["slang", "formal"],
    )
    return dict(zip(kamus["slang"].str.strip(), kamus["formal"].str.strip()))


@lru_cache(maxsize=1)
def load_stopwords() -> set[str]:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
        StopWordRemoverFactory,
    )

    return set(StopWordRemoverFactory().get_stop_words()) - NEGASI


def normalize_slang(text: str) -> str:
    """Ganti kata tidak baku per token; hasil mapping bisa berisi >1 kata."""
    slang = load_slang()
    return " ".join(slang.get(word, word) for word in text.split())


def clean_contextual(text: str) -> str:
    return normalize_slang(basic_clean(text))


def clean_lexical(text: str) -> str:
    stopwords = load_stopwords()
    return " ".join(
        word for word in clean_contextual(text).split() if word not in stopwords
    )
