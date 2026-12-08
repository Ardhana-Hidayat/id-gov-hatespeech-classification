"""Unduh dataset mentah dari Kaggle ke `data/raw/`.

Dataset: Indonesian Abusive and Hate Speech Twitter Text
(Ibrohim & Budi, 2019), lisensi CC BY-NC-SA 4.0.

Jalankan dari root repository:
    python src/download_data.py

Script membutuhkan kredensial Kaggle yang valid. Jika `kagglehub` belum
terpasang, jalankan `pip install -r requirements.txt` terlebih dahulu.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATASET = "ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text"
FILES = ("data.csv", "new_kamusalay.csv", "abusive.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_file(root: Path, name: str) -> Path:
    matches = [path for path in root.rglob(name) if path.is_file()]
    if not matches:
        raise FileNotFoundError(f"{name} tidak ditemukan di {root}")
    if len(matches) > 1:
        raise RuntimeError(f"{name} ditemukan lebih dari sekali: {matches}")
    return matches[0]


def validate(raw_dir: Path) -> None:
    data = pd.read_csv(raw_dir / "data.csv", encoding="latin1")
    dictionary = pd.read_csv(
        raw_dir / "new_kamusalay.csv", encoding="latin1", header=None
    )
    abusive = pd.read_csv(raw_dir / "abusive.csv", encoding="latin1")

    assert data.shape == (13169, 13), f"data.csv tidak sesuai: {data.shape}"
    assert {"Tweet", "HS"}.issubset(data.columns)
    assert dictionary.shape == (15167, 2), (
        f"new_kamusalay.csv tidak sesuai: {dictionary.shape}"
    )
    assert abusive.shape == (125, 1), f"abusive.csv tidak sesuai: {abusive.shape}"

    print(f"data.csv          : {data.shape[0]:,} baris x {data.shape[1]} kolom")
    print(f"new_kamusalay.csv : {dictionary.shape[0]:,} pasangan kata")
    print(f"abusive.csv       : {abusive.shape[0]:,} kata")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Timpa file yang sudah ada di data/raw/.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in FILES if not (RAW_DIR / name).exists()]
    if not missing and not args.force:
        print("Semua file sudah ada di data/raw/. Gunakan --force untuk menimpa.")
        validate(RAW_DIR)
        return

    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit(
            "kagglehub belum terpasang. Jalankan: pip install -r requirements.txt"
        ) from error

    print(f"Mengunduh {DATASET} ...")
    cache_dir = Path(kagglehub.dataset_download(DATASET))
    print(f"Cache Kaggle: {cache_dir}")

    for name in FILES:
        source = find_file(cache_dir, name)
        target = RAW_DIR / name
        if target.exists() and not args.force:
            print(f"Lewati {name} (sudah ada)")
            continue
        shutil.copy2(source, target)
        print(f"Tersimpan: {target} ({target.stat().st_size / 1024**2:.2f} MB)")

    validate(RAW_DIR)
    print("\nSHA-256:")
    for name in FILES:
        print(f"  {name}: {sha256(RAW_DIR / name)}")


if __name__ == "__main__":
    main()
