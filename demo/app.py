"""Demo Streamlit Ã¢â‚¬â€ Klasifikasi Ujaran Kebencian (IndoBERT fine-tuning).

Model final: checkpoint retrain 10 epoch, lr 2e-5, best epoch 8.
Preprocessing meniru persis notebook 02_data_preparation.ipynb
(basic_clean + normalisasi slang), karena model dilatih pada kolom
text_clean_contextual.

Checkpoint 474,8 MB tidak bisa masuk repo GitHub (batas 100 MiB):
- Lokal: dibaca dari ../models/indobert_10epoch_retrain.pt
- Cloud (Streamlit Community Cloud): diunduh dari Hugging Face Hub.
  Ganti HF_REPO_ID di bawah dengan repo model milikmu, atau set
  environment variable HF_MODEL_REPO.

Jalankan lokal:  py -3.14 -m streamlit run demo/app.py
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "indobenchmark/indobert-base-p1"
KAMUS = ROOT / "new_kamusalay.csv"
MAX_LENGTH = 128

HF_REPO_ID = os.environ.get("HF_MODEL_REPO", "ardhana-hidayat/indobert-hate-speech")
CHECKPOINT_NAME = "indobert_10epoch_retrain.pt"


def resolve_checkpoint() -> Path:
    for candidate in (ROOT.parent / "models" / CHECKPOINT_NAME, ROOT / CHECKPOINT_NAME):
        if candidate.exists():
            return candidate
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=CHECKPOINT_NAME))


# --- Preprocessing: identik dengan notebook 02 (cell 5) ---
RE_ENTITY = re.compile(r"\b(?:user|url|rt)\b", flags=re.I)
RE_HEX = re.compile(r"\\x[0-9a-fA-F]{2}")
RE_SIMBOL = re.compile(r"[^A-Za-z\s]+")
RE_SPASI = re.compile(r"\s+")


def basic_clean(text: str) -> str:
    t = RE_ENTITY.sub(" ", str(text))
    t = RE_HEX.sub(" ", t)
    t = RE_SIMBOL.sub(" ", t)
    return RE_SPASI.sub(" ", t).strip().lower()


@st.cache_resource(show_spinner=False)
def load_slang() -> dict[str, str]:
    if not KAMUS.exists():
        return {}
    slang: dict[str, str] = {}
    with open(KAMUS, encoding="latin1", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                slang[row[0].strip()] = row[1].strip()
    return slang


def normalize_slang(text: str, slang: dict[str, str]) -> str:
    return " ".join(slang.get(word, word) for word in text.split())


def clean_contextual(text: str, slang: dict[str, str]) -> str:
    return normalize_slang(basic_clean(text), slang)


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=2)
    model = AutoModelForSequenceClassification.from_config(config)
    state = torch.load(resolve_checkpoint(), map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state)
    model.eval()
    return tokenizer, model


def predict_proba(text: str, tokenizer, model, slang: dict[str, str]) -> tuple[str, float]:
    cleaned = clean_contextual(text, slang)
    enc = tokenizer(
        [cleaned],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits
    prob_hs = torch.softmax(logits, dim=-1)[0, 1].item()
    return cleaned, prob_hs


EXAMPLES = {
    "Info pemerintahan (netral)": "Pemerintah mengumumkan kebijakan baru untuk meningkatkan layanan publik bagi masyarakat.",
    "Kritik kebijakan (netral)": "Kebijakan ini perlu dievaluasi ulang karena dampaknya belum terasa oleh masyarakat.",
    "Ujaran kebencian": "Kelompok itu memang tidak pantas tinggal di negara ini, usir saja mereka semua.",
}


def main() -> None:
    st.set_page_config(page_title="Demo Klasifikasi Ujaran Kebencian", page_icon="Ã°Å¸â€ºÂ¡Ã¯Â¸Â")
    st.title("Klasifikasi Ujaran Kebencian Ã¢â‚¬â€ IndoBERT")
    st.caption(
        "Demo proyek EAS Data Science: deteksi ujaran kebencian pada informasi "
        "pemerintahan Indonesia. Sistem bersifat human-in-the-loop Ã¢â‚¬â€ hasil model "
        "adalah bahan pertimbangan moderator, bukan penghapus otomatis."
    )

    with st.sidebar:
        st.header("Model")
        st.markdown(
            "- **Arsitektur:** IndoBERT (`indobenchmark/indobert-base-p1`)\n"
            "- **Checkpoint:** retrain 10 epoch, lr 2e-5, best epoch 8\n"
            "- **Validation @0,50:** Macro F1 0,8736 Ã‚Â· Precision HS 0,8835\n"
            "- **Test @0,50:** Macro F1 0,8703 Ã‚Â· Precision HS 0,8737 Ã‚Â· Recall HS 0,8218\n"
        )
        threshold = st.slider(
            "Threshold keputusan (prob. HS)",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
            help="Default 0,50: semua target proyek (Macro F1 Ã¢â€°Â¥0,85, Precision HS Ã¢â€°Â¥0,85) "
            "tercapai pada titik ini di test set.",
        )

    example = st.selectbox("Contoh teks", ["(tulis sendiri)"] + list(EXAMPLES))
    default_text = "" if example == "(tulis sendiri)" else EXAMPLES[example]
    text = st.text_area("Teks yang akan diklasifikasi", value=default_text, height=120)

    if st.button("Klasifikasi", type="primary", disabled=not text.strip()):
        tokenizer, model = load_model()
        slang = load_slang()
        cleaned, prob_hs = predict_proba(text, tokenizer, model, slang)
        is_hs = prob_hs >= threshold

        if is_hs:
            st.error(f"Terindikasi UJARAN KEBENCIAN Ã¢â‚¬â€ probabilitas HS {prob_hs:.1%}")
        else:
            st.success(f"Tidak terindikasi ujaran kebencian Ã¢â‚¬â€ probabilitas HS {prob_hs:.1%}")
        st.progress(prob_hs, text=f"Probabilitas HS: {prob_hs:.4f} (threshold {threshold:.2f})")
        with st.expander("Teks setelah preprocessing (yang dilihat model)"):
            st.code(cleaned or "(kosong setelah cleaning)")


if __name__ == "__main__":
    main()
