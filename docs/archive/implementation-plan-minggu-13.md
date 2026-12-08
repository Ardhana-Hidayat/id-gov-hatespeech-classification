# RENCANA IMPLEMENTASI MINGGU 13: [M → O] TUNING ADVANCED & DESAIN DEEP LEARNING

**Mata Kuliah:** Data Science (Semester 5)  
**Proyek:** Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning  
**Keterkaitan SDG:** **SDG 16** (*Peace, Justice and Strong Institutions*) — Target 16.10 & 16.7  
**Tim Pengusul:**
1. **Ardhana Syah Hidayat (244311037)** — Anggota 1 (Lead Tuning Baseline & Desain Deep Learning)
2. **Muhammad Adam Al-Kidri (244311050)** — Anggota 2 (Lead Tuning Advanced XGBoost & Kontrol Overfitting)

---

## 1. Ringkasan Eksekutif & Sasaran Modul
Modul Minggu 13 memiliki dua sasaran utama:
1. **Optimasi Model ML Klasik (Tahap *Optimization*):** Meningkatkan performa model Baseline dan Advanced melalui *hyperparameter tuning* berbasis *Cross-Validation* serta menerapkan kontrol *overfitting* yang ketat—terutama untuk mengatasi ketertinggalan skor awal XGBoost (`82,22%`) terhadap Baseline (`84,14%`).
2. **Fine-Tuning Deep Learning (Model 3 — IndoBERT):** Menyiapkan tokenisasi Transformer, menguji learning rate, memilih checkpoint berdasarkan Macro F1 validation, dan mengevaluasi performa tanpa menggunakan test set. Test baru dipakai satu kali secara deskriptif pada finalisasi setelah checkpoint dan threshold dibekukan.

> [!IMPORTANT]
> **Protokol Integritas Data & Hardware:**
> 1. **Test Set Tidak Dipakai untuk Tuning:** Seluruh *Grid/Random Search* hanya menggunakan *Stratified Cross-Validation* pada `data/processed/train.csv` (9.105 baris) dan evaluasi pada `data/processed/val.csv` (1.951 baris). File `test.csv` tidak boleh dipakai untuk tuning. Pada finalisasi, `test.csv` dievaluasi satu kali secara deskriptif setelah checkpoint dan threshold dibekukan; hasilnya dilaporkan terpisah di Bab 7.2.3.1.
> 2. **Strategi Komputasi:** Tuning scikit-learn/XGBoost dijalankan di CPU lokal, sedangkan fine-tuning IndoBERT run awal menggunakan GPU yang disediakan Google Colab. Run ulang final menggunakan RTX 3050 6GB lokal. Tipe GPU spesifik untuk run Colab tidak tercatat.

---

## 2. Matriks Pembagian Tugas (*Responsibility Assignment Matrix*)

| Komponen Deliverable | Anggota Penanggung Jawab (*Lead*) | Rekan Kolaborator (*Reviewer*) | Artefak Luaran |
| :--- | :--- | :--- | :--- |
| **Tuning Model 1 (Baseline ML)** | **Ardhana Syah Hidayat (244311037)** | Muhammad Adam Al-Kidri | `notebooks/04_tuning_baseline_ml.ipynb` |
| **Fine-tuning & Evaluasi DL (Model 3)** | **Ardhana Syah Hidayat (244311037)** | Muhammad Adam Al-Kidri | `notebooks/05_tuning_indobert_dl.ipynb` |
| **Bab 6.5.1–6.5.5 (Laporan DL)** | **Ardhana Syah Hidayat (244311037)** | Muhammad Adam Al-Kidri | `docs/bab6-tuning-and-dl-design.md` (Bagian C) |
| **Tuning Model 2 (Advanced XGBoost)** | **Muhammad Adam Al-Kidri (244311050)** | Ardhana Syah Hidayat | `notebooks/04_tuning_advanced_ml.ipynb` |
| **Bab 6.2.4–6.2.5 (Tuning & Overfitting)** | **Muhammad Adam Al-Kidri (244311050)** | Ardhana Syah Hidayat | `docs/bab6-model-design.md` (Bagian 6.2.4–6.2.5) |
| **Verifikasi Akhir & Sinkronisasi Metrik** | **Ardhana & Muhammad Adam (Bersama)** | Dosen Pengampu / Asisten | `results/metrics_summary.csv` & Checklist |

---

## 3. Alur Kerja Teknis per Anggota

```mermaid
flowchart TD
    DataTrain["data/processed/train.csv (9.105 baris)"]
    DataVal["data/processed/val.csv (1.951 baris)"]

    subgraph Track1 ["Track 1: Ardhana Syah Hidayat"]
        TuneBase["04_tuning_baseline_ml.ipynb<br/>CV Pipeline TF-IDF + LogReg + Threshold"]
        DLDesign["05_tuning_indobert_dl.ipynb<br/>Fine-tuning IndoBERT (max_len=128)"]
        DLResult["Evaluasi IndoBERT:<br/>Metrik Validation & Threshold"]
        Bab65["Laporan Bab 6.5.1 - 6.5.5"]
    end

    subgraph Track2 ["Track 2: Muhammad Adam Al-Kidri"]
        SearchXGB["04_tuning_advanced_ml.ipynb<br/>RandomizedSearchCV (5-Fold Stratified CV)"]
        FixBottleneck["Perbaikan SVD (200-300) / Sparse TF-IDF<br/>+ 6 Fitur Gaya Penulisan"]
        OverfitCtrl["Kontrol Overfitting:<br/>Early Stopping, Subsample, L1/L2, Train vs Val"]
        Bab624["Laporan Bab 6.2.4 - 6.2.5"]
    end

    DataTrain --> TuneBase
    DataVal --> TuneBase
    DataTrain --> DLDesign --> DLResult --> Bab65
    DataVal --> DLDesign

    DataTrain --> SearchXGB --> FixBottleneck --> OverfitCtrl --> Bab624
    DataVal --> OverfitCtrl

    TuneBase --> Summary["Update results/metrics_summary.csv & Commit"]
    OverfitCtrl --> Summary
    DLResult --> Summary
```

---

### Track 1: Anggota 1 — Ardhana Syah Hidayat (244311037)
**Fokus:** Optimasi *Baseline* dan fine-tuning/evaluasi model Deep Learning IndoBERT.

#### A. Tuning Baseline (`notebooks/04_tuning_baseline_ml.ipynb`)
1. **Pipeline Search Space (5-Fold Stratified CV pada `train.csv`):**
   * `tfidf__ngram_range`: `[(1, 1), (1, 2)]`
   * `tfidf__max_features`: `[5000, 10000, 15000]`
   * `tfidf__min_df`: `[2, 3, 5]`
   * `clf__C`: `[0.1, 0.5, 1.0, 2.0, 5.0]`
   * `clf__class_weight`: `['balanced', None]`
2. **Optimasi Decision Threshold (pada `val.csv`):**
   * Menguji ambang batas probabilitas $\tau \in [0.30, 0.70]$ untuk mencari titik optimal antara **Macro F1-Score** dan **Precision Kelas 1** ($\ge 85\%$).
3. **Output:** Tabel perbandingan Baseline sebelum vs sesudah tuning dan penyimpanan metrik ke `results/baseline_tuned_val_metrics.json`.

#### B. Fine-Tuning Deep Learning (`notebooks/05_tuning_indobert_dl.ipynb`)
1. **Bab 6.5.1 (Pemilihan Model):**
   * Memilih **Transfer Learning — IndoBERT** (`indobenchmark/indobert-base-p1`).
   * Alasan: Mampu menangkap konteks dua arah (*bidirectional context*), negasi, dan sarkasme politik bahasa Indonesia yang gagal ditangkap oleh model berbasis frekuensi kata (TF-IDF).
2. **Bab 6.5.2 (Arsitektur, Inductive Bias & ringkasan parameter):**
   * Menjelaskan struktur 12 layer *Transformer Encoder*, 12 *attention heads*, `hidden_size=768`, dan *classification head* linier (`768 -> 2`).
   * Menjelaskan **Inductive Bias**: *Self-Attention* (ketergantungan jarak jauh antar kata), *Positional Encoding* (urutan kata bermakna), dan *Pre-trained Indonesian Language Prior*.
   * Menampilkan ringkasan parameter eksplisit (`total parameters` ±124,4 juta dan `trainable parameters` per komponen layer) sebagai padanan `model.summary()` di PyTorch.
3. **Bab 6.5.3 (Tokenisasi Khusus DL):**
   * Input menggunakan kolom **`text_clean_contextual`** (kata negasi utuh).
   * Tokenisasi via `AutoTokenizer.from_pretrained('indobenchmark/indobert-base-p1')` dengan `max_length=128`, `padding='max_length'`, `truncation=True` $\rightarrow$ menghasilkan tensor `input_ids` dan `attention_mask` berdimensi `(batch_size, 128)`.
4. **Bab 6.5.4–6.5.6 (Fine-Tuning, Evaluasi, dan Threshold):**
   * Membandingkan *learning rate* `2e-5` dan `3e-5` selama 10 epoch di Colab, dengan `AdamW(weight_decay=0.01)`, pembobotan kelas, *warmup*, dan *gradient clipping*. Hasil run awal: Macro F1 terbaik 0,8764 (2e-5, epoch 2) dan 0,8753 (3e-5, epoch 6).
   * Checkpoint run awal `2e-5` tidak tersedia saat finalisasi; konfigurasi `2e-5` dijalankan ulang pada RTX 3050 6GB. Best epoch run ulang adalah 8 dengan Macro F1 0,8736, Precision HS 0,8835, dan Recall HS 0,8192 pada threshold 0,50. Checkpoint final `models/indobert.pt` berasal dari run ulang ini. Threshold validation final 0,00184268 menghasilkan Precision HS 0,8509, Recall HS 0,8519, dan Macro F1 0,8713. Plot run ulang: `fig12_indobert_10epoch_retrain_loss.png` dan `fig13_indobert_10epoch_retrain_metrics.png`.
5. **Evaluasi Test Deskriptif Final (6 Desember 2026):** Setelah checkpoint dan threshold dikunci, `src/evaluate_indobert_final_test.py` dijalankan satu kali pada 1.952 sampel test dengan `--batch-size 8` dan `device: cuda` (RTX 3050 6GB). Hasil diverifikasi: hash checkpoint `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`, `test_used_for_threshold_selection: false`, waktu inferensi 17,71 detik. Artefak: `results/indobert_10epoch_retrain_test_metrics.json`; ringkasan dan caveat ada di Bab 7.2.3.1 laporan utama. Test yang sama telah dipakai untuk checkpoint historis 4 epoch, sehingga hasil ini deskriptif, bukan holdout independen.

---

### Track 2: Anggota 2 — Muhammad Adam Al-Kidri (244311050)
**Fokus:** Mengatasi *information bottleneck* pada XGBoost, melakukan pencarian hiperparameter sistematis, dan mendokumentasikan kontrol *overfitting*.

#### A. Tuning Advanced XGBoost (`notebooks/04_tuning_advanced_ml.ipynb`)
1. **Perbaikan Representasi Fitur (Mengatasi Kelemahan Minggu 3):**
   * Menguji dua skenario fitur:
     * **Skenario A:** Meningkatkan komponen `TruncatedSVD` (mis. `n_components` = `200` atau `300`) + 6 fitur gaya penulisan.
     * **Skenario B:** Menggabungkan langsung TF-IDF *sparse* (`scipy.sparse.hstack`) + 6 fitur gaya penulisan ternormalisasi agar tidak ada informasi leksikal yang terbuang.
   * Memilih representasi terbaik berdasarkan skor validasi.
2. **Hyperparameter Tuning (`RandomizedSearchCV` dengan 5-Fold Stratified CV):**
   * Mencatat *Search Space* secara eksplisit:
     * `n_estimators`: `[100, 200, 300, 500]`
     * `max_depth`: `[3, 4, 6, 8]`
     * `learning_rate`: `[0.03, 0.05, 0.1, 0.15]`
     * `min_child_weight`: `[1, 3, 5]`
     * `subsample`: `[0.7, 0.8, 0.9, 1.0]`
     * `colsample_bytree`: `[0.6, 0.8, 1.0]`
     * `reg_alpha` ($L_1$): `[0, 0.1, 1.0]`
     * `reg_lambda` ($L_2$): `[1.0, 2.0, 5.0]`
   * Mencatat **Best Parameters** dan perbandingan skor **Sebelum vs Sesudah Tuning** pada `val.csv` (Bab 6.2.4).

#### B. Kontrol Overfitting (Bab 6.2.5)
1. **Implementasi Early Stopping:**
   * Melatih ulang konfigurasi terbaik dengan `early_stopping_rounds=20` dan `eval_set=[(X_train, y_train), (X_val, y_val)]`.
2. **Analisis Kurva Belajar (*Learning Curve*) & Gap Generalisasi:**
   * Memplot kurva *Train Log-Loss vs Validation Log-Loss* per iterasi *boosting*.
   * Membandingkan skor **Train Macro F1 vs Validation Macro F1** untuk membuktikan bahwa regularisasi (`max_depth` terbatas, `subsample`, `colsample_bytree`, $L_1/L_2$, dan *early stopping*) berhasil menahan *gap* overfitting.
3. **Output:** Menyimpan hasil ke `results/advanced_tuned_val_metrics.json` dan memperbarui `results/metrics_summary.csv`.

---

## 4. Timeline Eksekusi Kerja

```text
Sesi 1: Tuning ML Klasik (Est. 2–3 jam)
├── Ardhana : Implementasi & eksekusi `04_tuning_baseline_ml.ipynb`
├── Adam    : Eksperimen SVD/Sparse + `RandomizedSearchCV` di `04_tuning_advanced_ml.ipynb`
└── Target  : Best parameters & skor CV/Val sebelum vs sesudah tuning tercatat

Sesi 2: Kontrol Overfitting & Desain Deep Learning (Est. 2–3 jam)
├── Adam    : Plot learning curve Train vs Val + early stopping + Bab 6.2.4–6.2.5
├── Ardhana : Uji learning rate IndoBERT, evaluasi validation, dan ekspor metrik
└── Target  : `05_tuning_indobert_dl.ipynb` memuat alur fine-tuning dan evaluasi IndoBERT di Google Colab GPU

Sesi 3: Integrasi Dokumentasi & Commit (Est. 1 jam)
├── Bersama : Melengkapi laporan Bab 6.2.4–6.2.5 dan Bab 6.5.1–6.5.5
├── Bersama : Verifikasi seluruh checklist `docs/tuning-model.md`
└── Bersama : Commit ketiga notebook (`04_*`) ke branch masing-masing / main
```

---

## 5. Checklist Verifikasi Akhir (`docs/tuning-model.md`)

- [x] **Pemisahan data:** Run awal dan run ulang 10 epoch hanya menggunakan train/validation untuk training serta pemilihan checkpoint/threshold. `test.csv` telah dipakai untuk evaluasi historis checkpoint 4 epoch, lalu satu kali untuk evaluasi deskriptif checkpoint run ulang setelah keputusan dibekukan; hasil run ulang bukan holdout independen.
- [x] **Bab 6.2.4 Lengkap:** *Search space*, *best parameters*, dan tabel perbandingan skor sebelum vs sesudah tuning tercatat.
- [x] **Bab 6.2.5 Lengkap:** Kontrol *overfitting* dijelaskan dan dibuktikan lewat perbandingan skor *Train vs Validation* serta kurva *early stopping*.
- [x] **Arsitektur DL Ditentukan:** IndoBERT (`indobenchmark/indobert-base-p1`) dengan 12 encoder, 12 attention heads, dan `hidden_size=768` digunakan sebagai satu-satunya model Deep Learning.
- [x] **Ringkasan Model Tersedia:** Notebook menghitung jumlah parameter IndoBERT (124.442.882 total dan trainable).
- [x] **Fine-tuning dan Evaluasi Validation:** Run awal 10 epoch mencatat `2e-5` epoch 2; run ulang final mencatat `2e-5` epoch 8 dengan Macro F1 0,8736 dan metrik validation lengkap.
- [x] **Perbandingan Kandidat 10 Epoch:** Riwayat dan waktu kedua kandidat run awal (2e-5 dan 3e-5) tercatat di `results/dl_indobert_10epoch_val_metrics.json`; riwayat run ulang tercatat di `results/dl_indobert_10epoch_retrain_val_metrics.json`.
- [x] **Artefak Metrik DL:** Notebook `05_tuning_indobert_dl.ipynb`, metrik historis `results/dl_indobert_val_metrics.json`, metrik run awal 10 epoch `results/dl_indobert_10epoch_val_metrics.json`, metrik run ulang `results/dl_indobert_10epoch_retrain_val_metrics.json`, dan hasil test deskriptif `results/indobert_10epoch_retrain_test_metrics.json` tersedia.
- [x] **Checkpoint Final 10 Epoch:** `models/indobert.pt` adalah checkpoint final dari run ulang (`lr=2e-5`, best epoch 8); checkpoint run awal tidak tersedia. Salinan training tersimpan di `models/indobert_10epoch_retrain.pt`.
- [x] **Plot 10 Epoch:** Plot run awal tersedia di `docs/figures/fig10_indobert_10epoch_loss.png` dan `docs/figures/fig11_indobert_10epoch_metrics.png`; plot run ulang tersedia di `docs/figures/fig12_indobert_10epoch_retrain_loss.png` dan `docs/figures/fig13_indobert_10epoch_retrain_metrics.png`.
- [x] **Threshold Final IndoBERT:** Threshold validation final 0,00184268 dengan Precision HS 0,8509, Recall HS 0,8519, dan Macro F1 0,8713; `target_met: true`, `test_set_used: false`. Artefak: `results/indobert_10epoch_threshold_validation.json`.
- [x] **Evaluasi Test Deskriptif Run Ulang:** Dievaluasi satu kali pada 6 Desember 2026 memakai `src/evaluate_indobert_final_test.py`; 1.952 sampel, `device: cuda`, hash checkpoint `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`, waktu inferensi 17,71 detik. JSON hasil diverifikasi dan tersimpan di `results/indobert_10epoch_retrain_test_metrics.json`; caveat test yang pernah dipakai tercatat di Bab 7.2.3.1.
- [ ] **Asistensi Checkpoint 3:** Bahan diskusi disiapkan di `docs/checkpoint-3-indobert-assistance.md`; pertemuan dan bukti asistensi belum dikonfirmasi.
