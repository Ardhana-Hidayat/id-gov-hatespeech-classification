"""Demo Streamlit klasifikasi ujaran kebencian berbasis IndoBERT.

Satu-satunya app demo proyek (lokal + Streamlit Community Cloud):
    py -3.14 -m streamlit run demo/app.py
    https://id-gov-hatespeech.streamlit.app/

Logika inferensi mengikuti checkpoint dan preprocessing yang dipakai laporan:
- checkpoint : models/indobert_10epoch_retrain.pt (lokal) atau Hugging Face
               Hub ardhana-hidayat/indobert-hate-speech (cloud, karena file
               474,8 MB melewati batas 100 MiB GitHub)
- teks input : text_clean_contextual (stopword dipertahankan), kamus slang
               demo/new_kamusalay.csv
- threshold  : 0,50 (dapat diubah di panel hasil)
"""

import csv
import html
import os
import re
from functools import lru_cache
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LENGTH = 128
DEFAULT_THRESHOLD = 0.50
HF_REPO_ID = os.environ.get("HF_MODEL_REPO", "ardhana-hidayat/indobert-hate-speech")
CHECKPOINT_NAME = "indobert_10epoch_retrain.pt"

# Angka terverifikasi dari results/*.json (checkpoint 10 epoch, epoch 8).
VAL_MACRO_F1 = "0,8736"
TEST_MACRO_F1 = "0,8703"
TEST_PRECISION_HS = "0,8737"


def resolve_checkpoint() -> Path:
    for candidate in (ROOT.parent / "models" / CHECKPOINT_NAME, ROOT / CHECKPOINT_NAME):
        if candidate.exists():
            return candidate
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=CHECKPOINT_NAME))


# --- Preprocessing: identik notebook 02 / src/text_preprocessing.py ---
RE_ENTITY = re.compile(r"\b(?:user|url|rt)\b", flags=re.I)
RE_HEX = re.compile(r"\\x[0-9a-fA-F]{2}")
RE_SIMBOL = re.compile(r"[^A-Za-z\s]+")
RE_SPASI = re.compile(r"\s+")


def basic_clean(text: str) -> str:
    cleaned = RE_ENTITY.sub(" ", str(text))
    cleaned = RE_HEX.sub(" ", cleaned)
    cleaned = RE_SIMBOL.sub(" ", cleaned)
    return RE_SPASI.sub(" ", cleaned).strip().lower()


@lru_cache(maxsize=1)
def load_slang() -> dict[str, str]:
    kamus = ROOT / "new_kamusalay.csv"
    if not kamus.exists():
        return {}
    slang: dict[str, str] = {}
    with open(kamus, encoding="latin1", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                slang[row[0].strip()] = row[1].strip()
    return slang


def clean_contextual(text: str) -> str:
    slang = load_slang()
    return " ".join(slang.get(word, word) for word in basic_clean(text).split())


EXAMPLES = [
    (
        "Netral",
        "PAGELARAN BUDAYA MINANGKABAU 2018; Event Terspektakuler dan Terbesar yang dinantikan...",
    ),
    (
        "Kritik kebijakan",
        "Kritik kebijakan pendidikan harus disampaikan dengan data yang benar.",
    ),
    (
        "Kebencian",
        "Dasar rezim ini bodoh, rakyat menderita!",
    ),
]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #fafafa;
  --surface: #ffffff;
  --border: #e4e4e7;
  --text: #18181b;
  --muted: #71717a;
  --accent: #18181b;
  --accent-hover: #27272a;
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, BlinkMacSystemFont,
    'Segoe UI', sans-serif;
}

.stApp { background: var(--bg); }

#MainMenu, footer, header[data-testid="stHeader"] {
  visibility: hidden;
  height: 0;
}
[data-testid="stToolbar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
  display: none;
}

.block-container {
  max-width: 1080px;
  padding-top: 2.5rem;
  padding-bottom: 2rem;
}

.app-header { margin-bottom: 1.5rem; }
.app-header h1 {
  margin: 0;
  font-size: 28px;
  line-height: 1.2;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--text);
}
.app-header p {
  margin: 0.45rem 0 0;
  font-size: 13px;
  color: var(--muted);
}

.section-label {
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 0.75rem;
}

/* Kartu input/hasil: st.container(border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px 22px;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}

/* Textarea */
[data-testid="stTextArea"] textarea,
div[data-baseweb="textarea"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
  font-size: 14px !important;
  line-height: 1.55 !important;
}
[data-testid="stTextArea"] textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 1px var(--accent) !important;
  outline: none !important;
}

/* Tombol */
.stButton > button {
  border-radius: 8px;
  font-family: inherit;
  font-weight: 600;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
  background: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: #3f3f46 !important;
  font-size: 12.5px;
  padding: 0.38rem 0.7rem;
  border-radius: 8px;
}
.stButton > button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {
  background: #f4f4f5 !important;
  border-color: #d4d4d8 !important;
}

/* Slider mengikuti primaryColor hitam; rapikan labelnya */
[data-testid="stSlider"] label {
  color: var(--muted) !important;
  font-size: 12px !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
  border-color: var(--accent) !important;
  background: var(--accent) !important;
}

/* Expander */
[data-testid="stExpander"] details {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
[data-testid="stExpander"] summary {
  font-size: 12.5px;
  color: var(--muted);
}

/* Badge hasil */
.badge {
  display: inline-block;
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 600;
  line-height: 1.2;
  border: 1px solid;
}
.badge-hs {
  background: #fef2f2;
  color: #991b1b;
  border-color: #fecaca;
}
.badge-nonhs {
  background: #f0fdf4;
  color: #166534;
  border-color: #bbf7d0;
}

.prob-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  margin-top: 0.6rem;
}
.prob-label { font-size: 12.5px; color: var(--muted); }
.prob-value {
  font-size: 26px;
  font-weight: 600;
  letter-spacing: -0.03em;
  color: var(--text);
}
.prob-track {
  height: 8px;
  border-radius: 999px;
  background: #f4f4f5;
  overflow: hidden;
  margin: 0.55rem 0 0.35rem;
}
.prob-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}
.prob-caption { font-size: 11.5px; color: var(--muted); }

.empty-state {
  min-height: 190px;
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  color: var(--muted);
  font-size: 13px;
  border: 1px dashed var(--border);
  border-radius: 8px;
  padding: 1rem;
}

.notice {
  margin-top: 0.75rem;
  padding: 10px 12px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  color: var(--muted);
  font-size: 12.5px;
  line-height: 1.5;
}

.metric-strip {
  margin-top: 1.4rem;
  padding-top: 0.9rem;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 11.5px;
  line-height: 1.6;
}
.metric-strip strong { color: #3f3f46; font-weight: 600; }

.footer-note {
  margin-top: 1.4rem;
  padding-top: 0.9rem;
  border-top: 1px solid var(--border);
  color: var(--muted);
  font-size: 11px;
  line-height: 1.6;
}

@media (max-width: 768px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.5rem; }
  .app-header h1 { font-size: 24px; }
  div[data-testid="stVerticalBlockBorderWrapper"] { padding: 16px; }
  .prob-value { font-size: 23px; }
}
"""


@st.cache_resource(show_spinner=False)
def load_model():
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_labels = 2
    config.id2label = {0: "Non-HS", 1: "HS"}
    config.label2id = {"Non-HS": 0, "HS": 1}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_config(config)
    state = torch.load(resolve_checkpoint(), map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def predict_hs(model, tokenizer, device, text: str) -> float:
    encoded = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**encoded).logits
        probability = torch.softmax(logits, dim=-1)[0, 1].item()
    return float(probability)


def set_example(value: str) -> None:
    st.session_state.text = value
    st.session_state.last_result = None


def inject_style() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def format_id(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def main() -> None:
    st.set_page_config(
        page_title="Klasifikasi Ujaran Kebencian",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_style()

    st.markdown(
        """
        <div class="app-header">
          <h1>Klasifikasi Ujaran Kebencian</h1>
          <p>IndoBERT · human-in-the-loop, bukan penghapus otomatis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "text" not in st.session_state:
        st.session_state.text = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    if "model_loaded" not in st.session_state:
        try:
            with st.spinner("Memuat model IndoBERT..."):
                st.session_state.model_bundle = load_model()
            st.session_state.model_loaded = True
        except Exception as error:
            st.markdown(
                f'<div class="notice">Gagal memuat model: '
                f"{html.escape(str(error))}</div>",
                unsafe_allow_html=True,
            )
            st.stop()
    model, tokenizer, device = st.session_state.model_bundle

    left, right = st.columns([1, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="section-label">Input</div>', unsafe_allow_html=True)

            chip_cols = st.columns(3, gap="small")
            for column, (label, example) in zip(chip_cols, EXAMPLES):
                with column:
                    st.button(
                        label,
                        key=f"chip_{label}",
                        on_click=set_example,
                        args=(example,),
                        use_container_width=True,
                    )

            st.text_area(
                "Teks masukan",
                key="text",
                height=220,
                placeholder="Tempel cuitan atau teks yang ingin diklasifikasi...",
                label_visibility="collapsed",
            )

            classify = st.button(
                "Klasifikasi",
                type="primary",
                use_container_width=True,
                disabled=not st.session_state.text.strip(),
            )

            if classify:
                cleaned = clean_contextual(st.session_state.text)
                if not cleaned:
                    st.session_state.last_result = None
                    st.markdown(
                        '<div class="notice">Teks tidak menyisakan kata setelah '
                        "preprocessing. Tambahkan kata yang bisa diklasifikasi.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    probability = predict_hs(model, tokenizer, device, cleaned)
                    st.session_state.last_result = {
                        "input": st.session_state.text,
                        "cleaned": cleaned,
                        "probability": probability,
                    }

    with right:
        with st.container(border=True):
            st.markdown('<div class="section-label">Hasil</div>', unsafe_allow_html=True)

            result = st.session_state.last_result
            if result is not None and result["input"] != st.session_state.text:
                result = None

            if result is None:
                st.markdown(
                    '<div class="empty-state">Hasil klasifikasi akan muncul di sini.</div>',
                    unsafe_allow_html=True,
                )
            else:
                probability = result["probability"]
                badge_slot = st.empty()
                st.markdown(
                    f"""
                    <div class="prob-row">
                      <span class="prob-label">Probabilitas HS</span>
                      <span class="prob-value">{format_id(probability)}</span>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill" style="width: {probability * 100:.1f}%"></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                threshold = st.slider(
                    "Ambang keputusan",
                    min_value=0.05,
                    max_value=0.95,
                    value=DEFAULT_THRESHOLD,
                    step=0.01,
                    format="%.2f",
                )
                is_hs = probability >= threshold
                badge_class = "badge-hs" if is_hs else "badge-nonhs"
                badge_text = "Hate Speech" if is_hs else "Non-Hate Speech"
                badge_slot.markdown(
                    f'<span class="badge {badge_class}">{badge_text}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class="prob-caption">
                      Ambang aktif: {format_id(threshold, 2)} · keputusan dihitung ulang
                      dari probabilitas yang tersimpan, tanpa inferensi ulang.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Teks setelah preprocessing"):
                    st.code(result["cleaned"], language=None)

    st.markdown(
        f"""
        <div class="metric-strip">
          <strong>Model:</strong> IndoBERT retrain 10 epoch · lr 2e-5 · epoch 8 ·
          <strong>Val Macro F1</strong> {VAL_MACRO_F1} ·
          <strong>Test @0,50 Macro F1</strong> {TEST_MACRO_F1} ·
          <strong>Precision HS</strong> {TEST_PRECISION_HS}
        </div>
        <div class="footer-note">
          Demo ini adalah alat bantu triase, bukan penghapus konten otomatis.
          Keputusan akhir tetap di tangan moderator. False positive berdampak pada
          kebebasan berpendapat; false negative berdampak pada keamanan ruang publik.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
