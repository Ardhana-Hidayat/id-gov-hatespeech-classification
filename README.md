# Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning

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
Dokumen pengajuan ide, proposal awal, serta hasil *data understanding* dan *data preparation* dapat diakses langsung melalui tautan berikut:
1. 📄 **[Lampiran B: Formulir Pengajuan Ide](./docs/pengajuan-ide.md)**
2. 📑 **[Proposal Singkat (Bab 1 – Bab 3 Versi Awal)](./docs/learning-problem.md)**
3. 📊 **[Bab 4 – 5: Data Understanding & Data Preparation](./docs/bab4-bab5-data-preparation.md)**
4. 📘 **[Laporan Akhir EAS (L-M-O-P)](./EAS_Laporan_Proyek_ML_LMOP.md)** — hasil evaluasi final pada test set, perbandingan tiga model, error analysis, dan kesimpulan.

---

## Ringkasan Learning Problem & Keterkaitan SDG

### 1. Kontribusi terhadap SDG 16 (Target 16.7 & 16.10)
Maraknya ujaran kebencian pada kolom diskusi kebijakan pemerintah mengaburkan kritik dan aspirasi warga negara yang konstruktif. Sistem klasifikasi NLP ini dirancang sebagai fondasi penyaringan otomatis untuk memisahkan ujaran kebencian dari kritik kebijakan yang sah, sehingga mendukung penyerapan aspirasi publik yang responsif sekaligus menjaga ruang informasi yang sehat.

### 2. Spesifikasi Learning Problem

| Komponen | Deskripsi Teknis |
| :--- | :--- |
| **Jenis Tugas ML** | *Supervised Learning — Binary Text Classification (NLP)* |
| **Target ($Y$)** | Kelas `1`: **Hate Speech** (Mengandung ujaran kebencian/hasutan pada wacana publik)<br>Kelas `0`: **Non-Hate Speech** (Informasi netral, diskusi umum, atau kritik kebijakan yang sah) |
| **Data ($X$)** | Teks unggahan media sosial berbahasa Indonesia (dinormalisasi dengan kamus *slang/alay* dan diekstraksi menjadi vektor fitur / token sekuens) |
| **Objective** | Memaksimalkan ketepatan deteksi ujaran kebencian sekaligus meminimalkan kesalahan pelabelan pada kritik masyarakat yang sah (*minimizing False Positives*) |
| **Metrik Evaluasi** | **Macro F1-Score** ($\ge 85\%$), **ROC-AUC** ($\ge 88\%$), serta **Precision** & **Recall** per kelas |

---

## Dataset
Proyek ini menggunakan dataset publik berbahasa Indonesia yang telah tervalidasi secara ilmiah:
* **Nama Dataset:** [Indonesian Abusive and Hate Speech Twitter Text](https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text) (Ibrohim & Budi, 2019).
* **Ukuran & Proporsi:** **13.169 baris teks** berbahasa Indonesia (~42,2% *Hate Speech* dan ~57,8% *Non-Hate Speech*), dilengkapi kamus normalisasi kata tidak baku (`new_kamusalay.csv`).
* **Strategi Pencegahan *Data Leakage*:** Pembagian data (*70% Train, 15% Validation, 15% Test*) dilakukan secara *stratified* sebelum proses ekstraksi fitur. Pembuatan kamus frekuensi kata (`TfidfVectorizer` / `Tokenizer`) hanya di-*fit* pada *Training Set*.

**Hasil data preparation** (detail di [Bab 4–5](./docs/bab4-bab5-data-preparation.md)):

| Split | Baris | Proporsi `HS=1` |
| :--- | ---: | ---: |
| Train | 9.105 | 42,26% |
| Validation | 1.951 | 42,23% |
| Test | 1.952 | 42,26% |

Dari 13.169 baris mentah: 28 baris berlabel konflik dan 126 duplikat teks dibuang, lalu 7 dokumen kosong setelah *cleaning* dibuang → **13.008 baris** final (`random_state=42`). Test set disegel sampai evaluasi akhir.

---

## Hasil Akhir pada Test Set (N = 1.952)

Test set digunakan untuk evaluasi historis checkpoint 4 epoch. Setelah seluruh konfigurasi dan threshold run ulang dibekukan pada validation set, checkpoint final run ulang dievaluasi satu kali secara deskriptif pada test yang sama; karena test telah dipakai sebelumnya, hasil run ulang bukan holdout independen. Angka lengkap, confusion matrix, dan error analysis ada di [Laporan Akhir EAS](./EAS_Laporan_Proyek_ML_LMOP.md).

| Model | Accuracy | Macro F1 | Precision HS | Recall HS | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: LogReg + TF-IDF | 0,8345 | 0,8306 | 0,8031 | 0,8061 | 0,9147 | 0,8905 |
| Advanced: XGBoost + SVD-200 | 0,8289 | 0,8239 | 0,8073 | 0,7818 | 0,9095 | 0,8936 |
| **Deep Learning: IndoBERT** | **0,8791** | **0,8762** | **0,8552** | **0,8594** | **0,9420** | **0,9121** |

IndoBERT historis 4 epoch mencapai seluruh target proyek pada test set: Macro F1 ≥ 0,85, ROC-AUC ≥ 0,88, dan Precision HS ≥ 0,85. Pada threshold 0,40 (dipilih dari validation), IndoBERT menghasilkan Macro F1 0,8779, Precision HS 0,8549, dan Recall HS 0,8642.

> **Catatan provenance:** angka test IndoBERT di atas berasal dari checkpoint historis **4 epoch** (`lr=3e-5`, `models/indobert_best.pt`). Checkpoint final run ulang **10 epoch** (`models/indobert.pt`) memiliki evaluasi validation: Macro F1 0,8736, Precision HS 0,8835, Recall HS 0,8192 pada threshold 0,50; threshold final validation 0,00184268 menghasilkan Precision HS 0,8509 dan Recall HS 0,8519. Checkpoint ini juga dievaluasi satu kali secara deskriptif pada test set (6 Desember 2026, 1.952 sampel, `device: cuda`): pada threshold 0,50 Macro F1 0,8703, Precision HS 0,8737, Recall HS 0,8218; pada threshold validation 0,00184268 Macro F1 0,8732, Precision HS 0,8483, Recall HS 0,8606. Karena test yang sama telah dipakai untuk run historis 4 epoch, hasil run ulang bersifat deskriptif dan bukan estimasi holdout independen. Detail ada di [Laporan Akhir EAS](./EAS_Laporan_Proyek_ML_LMOP.md), Bab 7.2.3.1.

---

## Arsitektur Tiga Model

| Tingkatan Model | Arsitektur / Metode | Input Fitur | Tujuan Eksperimen |
| :--- | :--- | :--- | :--- |
| **1. Baseline** | **Logistic Regression** | Vektor **TF-IDF** (*Unigram & Bigram*, `max_features=5000`) | Menetapkan batas bawah (*benchmark*) performa klasifikasi linier dan menganalisis bobot kata kunci utama. |
| **2. Advanced** | **XGBoost Classifier** | Komponen **TruncatedSVD (TF-IDF)** + *Engineered Features* (rasio huruf kapital, panjang teks, kepadatan tanda baca/kata kasar) | Menguji kemampuan algoritma *gradient boosting* dalam menangkap interaksi non-linier antara gaya penulisan dan fitur leksikal. |
| **3. Deep Learning** | **Fine-tuning IndoBERT (`indobenchmark/indobert-base-p1`)** | `input_ids` & `attention_mask` hasil tokenisasi `text_clean_contextual` | Memanfaatkan konteks dua arah Transformer pralatih bahasa Indonesia untuk klasifikasi ujaran kebencian. Dievaluasi final pada test set dengan Macro F1 **0,8762**. |

---

## Struktur Direktori Repository

```text
├── data/                              # Dataset lokal (diabaikan oleh Git)
│   ├── raw/                           # data.csv, new_kamusalay.csv, abusive.csv
│   └── processed/                     # train.csv, val.csv, test.csv, split_manifest.json
├── docs/                              # Dokumentasi laporan dan pengajuan ide
│   ├── pengajuan-ide.md               # Deliverable 1: Formulir Lampiran B
│   ├── learning-problem.md            # Deliverable 2: Proposal Bab 1 - Bab 3
│   ├── bab4-bab5-data-preparation.md  # Deliverable 3: Data understanding & preparation
│   ├── bab6-model-design.md           # Bab 6: desain baseline & advanced
│   ├── bab6-tuning-and-dl-design.md   # Bab 6: tuning & desain DL
│   └── figures/                       # Gambar EDA, tuning, confusion matrix, training history
├── notebooks/                         # Jupyter Notebook eksperimen
│   ├── 01_learning_problem_eda.ipynb  # Bab 4: profil data, kondisi data, 5 visualisasi EDA
│   ├── 02_data_preparation.ipynb      # Bab 5: cleaning, feature engineering, split, transformasi
│   ├── 03_model_design_baseline_ml.ipynb   # Baseline: TF-IDF + Logistic Regression
│   ├── 03_model_design_advanced_ml.ipynb   # Advanced: SVD + fitur gaya + XGBoost
│   ├── 04_tuning_baseline_ml.ipynb         # Tuning baseline
│   ├── 04_tuning_advanced_ml.ipynb         # Tuning XGBoost
│   └── 05_tuning_indobert_dl.ipynb         # Fine-tuning IndoBERT di Google Colab T4
├── results/                           # Metrik validation & test (JSON/CSV), prediksi test
├── src/                               # Script evaluasi final dan pembuat artefak laporan
│   ├── check_data_preparation.py      # Cek artefak split: baris, kebocoran teks, hash test set
│   ├── evaluate_classical_test.py     # Evaluasi baseline & advanced pada test set
│   ├── evaluate_indobert_test.py      # Fine-tuning final + evaluasi IndoBERT pada test set
│   └── build_final_report_artifacts.py # Tabel ringkasan, grafik perbandingan, confusion matrix
├── EAS_Laporan_Proyek_ML_LMOP.md      # Laporan akhir EAS (L-M-O-P)
├── .gitignore                         # Mengabaikan dataset, model weights, dan cache
├── requirements.txt                   # Daftar pustaka Python
└── README.md                          # Dokumentasi utama proyek
```
