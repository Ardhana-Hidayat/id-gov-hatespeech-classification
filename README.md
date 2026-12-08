# Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning

**Demo aplikasi:** https://id-gov-hatespeech.streamlit.app/

![SDG 16](https://img.shields.io/badge/UN_SDG-16.10_Peace,_Justice_&_Strong_Institutions-00689D?style=for-the-badge)
![Task](https://img.shields.io/badge/Task-Indonesian_NLP_Text_Classification-blue?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Final_Report-success?style=for-the-badge)

Repository ini berisi dokumentasi, alur prapemrosesan bahasa alami (*Natural Language Processing*), dan eksperimen pemodelan untuk mengklasifikasikan ujaran kebencian (*hate speech*) pada diskursus informasi pemerintahan Indonesia di media sosial. Proyek ini dikembangkan guna mendukung ruang demokrasi digital yang sehat dan inklusif sesuai target **Sustainable Development Goals (SDG) 16**.

---

## Identitas Pengusul
* **Nama:** Ardhana Syah Hidayat (244311037) & Muhammad Adam Al-Kidri (244311050)
* **Mata Kuliah:** Data Science
* **Dosen Pengampu:** Gus Nanang Syaifuddin, S.Kom., M.Kom.

---

## Dokumen Deliverables
1. 📄 **[Lampiran B: Formulir Pengajuan Ide](./docs/pengajuan-ide.md)**
2. 📑 **[Proposal Singkat (Bab 1 – Bab 3 Versi Awal)](./docs/learning-problem.md)**
3. 📊 **[Bab 4 – 5: Data Understanding & Data Preparation](./docs/bab4-bab5-data-preparation.md)**
4. 📘 **[Laporan Akhir EAS (L-M-O-P)](./EAS_Laporan_Proyek_ML_LMOP.md)** — evaluasi test, perbandingan tiga model, error analysis, iterasi lifecycle, dan kesimpulan. Versi PDF: **[EAS_Laporan_Proyek_ML_LMOP.pdf](./EAS_Laporan_Proyek_ML_LMOP.pdf)**.
5. 🎬 **Video Pembahasan:** *(link YouTube/Drive diisi setelah rekaman; setelah mengganti link, jalankan `python src/build_report_pdf.py` untuk memperbarui PDF)*

---

## Ringkasan Learning Problem & Keterkaitan SDG

### 1. Kontribusi terhadap SDG 16 (Target 16.7 & 16.10)
Maraknya ujaran kebencian pada kolom diskusi kebijakan pemerintah mengaburkan kritik dan aspirasi warga negara yang konstruktif. Sistem klasifikasi NLP ini dirancang sebagai fondasi penyaringan otomatis untuk memisahkan ujaran kebencian dari kritik kebijakan yang sah, sehingga mendukung penyerapan aspirasi publik yang responsif sekaligus menjaga ruang informasi yang sehat.

### 2. Spesifikasi Learning Problem

| Komponen | Deskripsi Teknis |
| :--- | :--- |
| **Jenis Tugas ML** | *Supervised Learning — Binary Text Classification (NLP)* |
| **Target ($Y$)** | Kelas `1`: **Hate Speech** (mengandung ujaran kebencian/hasutan pada wacana publik)<br>Kelas `0`: **Non-Hate Speech** (informasi netral, diskusi umum, atau kritik kebijakan yang sah) |
| **Data ($X$)** | Teks unggahan media sosial berbahasa Indonesia (dinormalisasi dengan kamus *slang/alay* dan diekstraksi menjadi vektor fitur / token sekuens) |
| **Objective** | Memaksimalkan ketepatan deteksi ujaran kebencian sekaligus meminimalkan kesalahan pelabelan pada kritik masyarakat yang sah (*minimizing False Positives*) |
| **Metrik Evaluasi** | **Macro F1-Score** ($\ge 85\%$), **ROC-AUC** ($\ge 88\%$), serta **Precision** & **Recall** per kelas |

---

## Dataset
Proyek ini menggunakan dataset publik berbahasa Indonesia yang telah tervalidasi secara ilmiah:
* **Nama Dataset:** [Indonesian Abusive and Hate Speech Twitter Text](https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text) (Ibrohim & Budi, 2019), lisensi CC BY-NC-SA 4.0.
* **Ukuran & Proporsi:** **13.169 baris teks** berbahasa Indonesia (~42,2% *Hate Speech* dan ~57,8% *Non-Hate Speech*), dilengkapi kamus normalisasi kata tidak baku (`new_kamusalay.csv`) dan leksikon kasar (`abusive.csv`).
* **Strategi Pencegahan *Data Leakage*:** Pembagian data (*70% Train, 15% Validation, 15% Test*) dilakukan secara *stratified* sebelum proses ekstraksi fitur. Pembuatan kamus frekuensi kata (`TfidfVectorizer` / `Tokenizer`) hanya di-*fit* pada *Training Set*.

**Hasil data preparation** (detail di [Bab 4–5](./docs/bab4-bab5-data-preparation.md)):

| Split | Baris | Proporsi `HS=1` |
| :--- | ---: | ---: |
| Train | 9.105 | 42,26% |
| Validation | 1.951 | 42,23% |
| Test | 1.952 | 42,26% |

Dari 13.169 baris mentah: 28 baris berlabel konflik dan 126 duplikat teks dibuang, lalu 7 dokumen kosong setelah *cleaning* dibuang → **13.008 baris** final (`random_state=42`). Test set disegel selama training dan tuning.

---

## Hasil Akhir pada Test Set (N = 1.952)

Test set dipakai untuk evaluasi historis checkpoint IndoBERT 4 epoch. Setelah seluruh konfigurasi dan threshold run ulang 10 epoch dibekukan pada validation set, checkpoint final run ulang dievaluasi satu kali secara deskriptif pada test yang sama. Karena test telah dipakai sebelumnya, hasil run ulang **bukan holdout independen**. Angka lengkap, confusion matrix, dan error analysis ada di [Laporan Akhir EAS](./EAS_Laporan_Proyek_ML_LMOP.md).

| Model | Accuracy | Macro F1 | Precision HS | Recall HS | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: LogReg + TF-IDF | 0,8345 | 0,8306 | 0,8031 | 0,8061 | 0,9147 | 0,8905 |
| Advanced: XGBoost + SVD-200 | 0,8289 | 0,8239 | 0,8073 | 0,7818 | 0,9095 | 0,8936 |
| **Deep Learning: IndoBERT** | **0,8791** | **0,8762** | **0,8552** | **0,8594** | **0,9420** | **0,9121** |

IndoBERT historis 4 epoch mencapai seluruh target proyek pada test set: Macro F1 ≥ 0,85, ROC-AUC ≥ 0,88, dan Precision HS ≥ 0,85. Pada threshold 0,40 (dipilih dari validation), IndoBERT menghasilkan Macro F1 0,8779, Precision HS 0,8549, dan Recall HS 0,8642.

> **Catatan provenance:** angka test IndoBERT di atas berasal dari checkpoint historis **4 epoch** (`lr=3e-5`, `models/indobert_best.pt`). Checkpoint final run ulang **10 epoch** (`models/indobert.pt`) memiliki evaluasi validation: Macro F1 0,8736, Precision HS 0,8835, Recall HS 0,8192 pada threshold 0,50; threshold final validation 0,00184268 menghasilkan Precision HS 0,8509 dan Recall HS 0,8519. Checkpoint ini juga dievaluasi satu kali secara deskriptif pada test set (6 Desember 2026, 1.952 sampel, `device: cuda`): pada threshold 0,50 Macro F1 0,8703, Precision HS 0,8737, Recall HS 0,8218; pada threshold validation 0,00184268 Macro F1 0,8732, Precision HS 0,8483, Recall HS 0,8606. Karena test yang sama telah dipakai untuk run historis 4 epoch, hasil run ulang bersifat deskriptif dan bukan estimasi holdout independen. Detail ada di [Laporan Akhir EAS](./EAS_Laporan_Proyek_ML_LMOP.md), Bab 7.2.3.1.
>
> **Status protokol:** test set tidak dipakai untuk training/tuning, tetapi telah dibaca dua kali untuk evaluasi (4 epoch dan 10 epoch). Item checklist “test set hanya dievaluasi sekali” karena itu **tidak dipenuhi secara ketat**; lihat Bab 7.2 dan 10.3 laporan.

---

## Arsitektur Tiga Model

| Tingkatan Model | Arsitektur / Metode | Input Fitur | Tujuan Eksperimen |
| :--- | :--- | :--- | :--- |
| **1. Baseline** | **Logistic Regression** | Vektor **TF-IDF** (*Unigram & Bigram*, `max_features=10000`) | Menetapkan batas bawah (*benchmark*) performa klasifikasi linier dan menganalisis bobot kata kunci utama. |
| **2. Advanced** | **XGBoost Classifier** | Komponen **TruncatedSVD (TF-IDF, 200 komponen)** + *Engineered Features* (rasio huruf kapital, panjang teks, kepadatan tanda baca/kata kasar) | Menguji kemampuan algoritma *gradient boosting* dalam menangkap interaksi non-linier antara gaya penulisan dan fitur leksikal. |
| **3. Deep Learning** | **Fine-tuning IndoBERT (`indobenchmark/indobert-base-p1`)** | `input_ids` & `attention_mask` hasil tokenisasi `text_clean_contextual` | Memanfaatkan konteks dua arah Transformer pralatih bahasa Indonesia untuk klasifikasi ujaran kebencian. Dievaluasi final pada test set dengan Macro F1 **0,8762** (checkpoint historis 4 epoch). |

---

## Cara Menjalankan

### 1. Prasyarat
- Python 3.11+ (lingkungan uji: **Python 3.14.7**, Windows 11; `requirements-lock.txt` diuji pada versi ini).
- GPU NVIDIA disarankan untuk IndoBERT (uji: RTX 3050 6 GB, CUDA 12.8).
- Kredensial Kaggle untuk mengunduh dataset.

### 2. Setup lingkungan
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Untuk reproduksi versi yang diuji, gunakan `requirements-lock.txt`:
```powershell
pip install -r requirements-lock.txt
```
Untuk GPU CUDA 12.8, pasang PyTorch dari indeks resmi:
```powershell
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

### 3. Unduh dataset
```powershell
python src/download_data.py
```
Script menyalin `data.csv`, `new_kamusalay.csv`, dan `abusive.csv` ke `data/raw/`, lalu memvalidasi jumlah baris/kolom. Alternatif manual: unduh dari tautan Kaggle di atas dan letakkan ketiga file di `data/raw/`. `kagglehub` memakai kredensial di `~/.kaggle/kaggle.json` atau environment variable `KAGGLE_USERNAME`/`KAGGLE_KEY`.

### 4. Jalankan pipeline
```powershell
# Notebook 01 → 05 secara berurutan
jupyter lab

# Verifikasi split dan hash test set
python src/check_data_preparation.py

# Evaluasi final model klasik dan IndoBERT pada test set
python src/evaluate_classical_test.py
python src/evaluate_indobert_test.py

# Bangun ulang tabel/grafik laporan
python src/build_final_report_artifacts.py
```

> Notebook `05_tuning_indobert_dl.ipynb` membutuhkan GPU dan menjalankan dua kandidat learning rate 10 epoch (±1 jam pada RTX 3050). Notebook ini menulis metrik validation serta checkpoint ke `results/`; jangan jalankan in-place jika artefak otoritatif sedang diverifikasi.

### 5. Coba prototipe triase
```powershell
python src/predict.py "Dasar rezim ini bodoh, rakyat menderita!"
python src/predict.py --json "Kritik kebijakan pendidikan harus disampaikan dengan data yang benar."
```
Model baseline dilatih ulang dari `data/processed/train.csv` (±1 detik). Output menyertakan probabilitas HS dan flag `needs_human_review`; sistem ini adalah alat bantu triase, **bukan penghapus konten otomatis**.

### 6. Jalankan demo Streamlit
Demo UI ada di `app.py`; logika inferensi tetap memakai checkpoint `models/indobert_10epoch_retrain.pt`, preprocessing `text_clean_contextual`, dan threshold default 0,50.

```powershell
# opsional: arahkan cache Hugging Face ke D: jika C: sempit
$env:HF_HOME="D:\hf-cache"

.\.venv\Scripts\python.exe -m streamlit run app.py

# alternatif satu perintah (PowerShell)
.\run_demo.ps1
```

Buka `http://localhost:8501`. Demo menyediakan tiga chip contoh (netral, kritik kebijakan, kebencian), slider ambang keputusan, progress bar probabilitas, dan expander teks setelah preprocessing. Tema ada di `.streamlit/config.toml`; `streamlit>=1.37,<2` sudah dicantumkan di `requirements.txt`.

> Gunakan environment proyek (`.venv`) karena global `py -3.14` belum tentu memiliki `torch`/`transformers`. Jika memakai `py -3.14 -m streamlit run app.py`, pastikan seluruh dependensi demo terpasang di environment tersebut.

![Demo Streamlit](docs/figures/fig14_demo_streamlit.png)

Hasil verifikasi checklist demo ada di [`docs/checklist-demo-streamlit.md`](docs/checklist-demo-streamlit.md).

---

### 7. Status eksekusi notebook

| Notebook | Output | Catatan |
| :--- | :---: | :--- |
| `01_learning_problem_eda.ipynb` | 19/19 cell | Dijalankan ulang dari data mentah. |
| `02_data_preparation.ipynb` | 15/15 cell | Menghasilkan `data/processed/` dan `split_manifest.json`. |
| `03_model_design_baseline_ml.ipynb` | 9/9 cell | Baseline Logistic Regression. |
| `03_model_design_advanced_ml.ipynb` | 11/11 cell | Advanced XGBoost + SVD + fitur gaya. |
| `03_model_design_dl.ipynb` | 5/5 cell | Baseline IndoBERT 2 epoch; dijalankan ulang 7 Des 2026. |
| `04_tuning_baseline_ml.ipynb` | 6/6 cell | Grid search baseline. |
| `04_tuning_advanced_ml.ipynb` | 10/11 cell | Cell terakhir hanya menyiapkan dict artefak. |
| `05_tuning_indobert_dl.ipynb` | 8/8 cell | Dua kandidat 10 epoch; dijalankan ulang 7 Des 2026 di RTX 3050. Angka otoritatif ada di `results/` (lihat catatan di notebook). |

> Output notebook 05 berasal dari run reproduksi. Angka yang dipakai laporan adalah hasil script `src/train_indobert_10epoch_retrain.py` dan `src/evaluate_indobert_final_test.py` di `results/`; karena nondeterminisme GPU, output notebook dapat berbeda sedikit.

## Struktur Direktori Repository

```text
├── data/
│   ├── raw/                           # data.csv, new_kamusalay.csv, abusive.csv (tidak di-commit)
│   └── processed/                     # train.csv, val.csv, test.csv, split_manifest.json
├── .streamlit/
│   └── config.toml                    # Tema demo Streamlit
├── docs/
│   ├── pengajuan-ide.md               # Deliverable 1: Formulir Lampiran B
│   ├── learning-problem.md            # Deliverable 2: Proposal Bab 1 - Bab 3
│   ├── bab4-bab5-data-preparation.md  # Deliverable 3: Data understanding & preparation
│   ├── bab6-model-design.md           # Bab 6: desain baseline & advanced
│   ├── bab6-tuning-and-dl-design.md   # Bab 6: tuning & desain DL
│   ├── panduan-evaluasi-final-indobert.md
│   ├── checkpoint-3-indobert-assistance.md
│   ├── checklist-demo-streamlit.md
│   ├── implementation-plan-*.md       # Rencana kerja internal
│   └── figures/                       # EDA, tuning, confusion matrix, training history, demo
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 03_model_design_dl.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   └── 05_tuning_indobert_dl.ipynb
├── results/                           # Metrik validation/test (JSON/CSV), prediksi test
├── src/
│   ├── check_data_preparation.py
│   ├── download_data.py               # Unduh dan validasi dataset mentah
│   ├── text_preprocessing.py          # Cleaning/normalisasi yang dipakai ulang
│   ├── predict.py                     # Prototipe triase human-in-the-loop
│   ├── evaluate_classical_test.py
│   ├── evaluate_indobert_test.py
│   ├── evaluate_indobert_validation.py
│   ├── evaluate_indobert_final_test.py
│   ├── train_indobert_10epoch_retrain.py
│   ├── subgroup_audit.py
│   ├── measure_indobert_inference.py
│   ├── build_final_report_artifacts.py
│   └── build_report_pdf.py
├── app.py                             # Demo Streamlit
├── run_demo.ps1                       # Launcher demo (venv proyek)
├── implementation-plan-demo-streamlit.md
├── EAS_Laporan_Proyek_ML_LMOP.md      # Laporan akhir EAS (L-M-O-P)
├── .gitignore
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

---

## Reproducibility & Catatan Etika

- Seed `42` dipakai pada split, NumPy, scikit-learn, XGBoost, dan PyTorch. Hasil GPU dapat berbeda sedikit karena nondeterminisme.
- `split_manifest.json` mencatat jumlah baris, proporsi split, dan hash teks test. File ini di-commit agar dapat diverifikasi tanpa membagikan dataset mentah.
- Dataset mentah tidak di-commit karena lisensi dan ukuran; gunakan `src/download_data.py`.
- Hasil test **bukan** dasar untuk memilih model/threshold. Threshold dipilih dari validation; lihat Bab 7.2.3 dan `results/indobert_10epoch_threshold_validation.json`.
- Sistem dirancang untuk **human-in-the-loop triage**. False positive berdampak pada kebebasan berpendapat; false negative berdampak pada keamanan ruang publik. Keputusan moderasi tidak boleh sepenuhnya otomatis.
- Sitasi dataset: Ibrohim, M. O., & Budi, I. (2019). *Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter*. ALW3, 46–57.

---

## Lisensi
Kode repository ini disediakan untuk keperluan akademik. Dataset mengikuti lisensi **CC BY-NC-SA 4.0** dari pemilik dataset; lihat [`data/README.md`](./data/README.md) dan [`data/citation.bib`](./data/citation.bib).
