# Laporan Progres Proyek Data Science — 3 Desember 2026

> **Dokumen historis.** Laporan ini disusun sebelum evaluasi test final dan run ulang 10 epoch selesai. Status terkini, angka final, dan caveat protokol ada di [Laporan Akhir EAS](./EAS_Laporan_Proyek_ML_LMOP.md). Jangan memakai status “belum dilakukan” di bawah sebagai status akhir proyek.

## Identitas Proyek

**Judul:** Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning  
**Mata Kuliah:** Data Science  
**Anggota:** Ardhana Syah Hidayat (244311037) dan Muhammad Adam Al-Kidri (244311050)  
**Fokus laporan:** Progres sampai dengan perancangan dan evaluasi model (Bab 6).

## 1. Ringkasan Eksekutif

Proyek ini membangun model klasifikasi teks biner untuk membedakan ujaran kebencian (*hate speech*, HS=1) dari teks non-hate speech (HS=0) berbahasa Indonesia. Data telah dipahami, dibersihkan, dan dibagi menjadi data latih, validasi, serta uji. Tiga pendekatan telah dieksperimenkan: Logistic Regression sebagai baseline, XGBoost sebagai model advanced, dan fine-tuning IndoBERT sebagai model deep learning.

Pada evaluasi **validation set**, IndoBERT memperoleh hasil tertinggi dengan **Macro F1 0,8788**, **ROC-AUC 0,9443**, dan **PR-AUC 0,9250**. Hasil ini melampaui target proyek untuk Macro F1 (≥0,85) dan ROC-AUC (≥0,88). Namun, precision kelas HS pada threshold default 0,50 adalah **0,8442**, sedikit di bawah target etis 0,85. **Test set belum digunakan**, sehingga angka yang disampaikan bukan hasil evaluasi final.

## 2. Data Understanding, EDA, dan Persiapan Data

### 2.1 Data Understanding

Dataset utama yang digunakan adalah *Indonesian Abusive and Hate Speech Twitter Text* (Ibrohim & Budi, 2019) dari Kaggle (`ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text`), dilengkapi dua berkas leksikon pendukung:

| Berkas | Ukuran / Dimensi | Keterangan | Peran dalam Pipeline |
| :--- | :--- | :--- | :--- |
| `data.csv` | **13.169 baris × 13 kolom** (1,77 MB, `latin1`) | Cuitan media sosial berbahasa Indonesia + label target & konteks | Sumber utama teks (`Tweet`) dan target biner (`HS`) |
| `new_kamusalay.csv` | **15.167 pasangan kata** (0,27 MB) | Pemetaan kata tidak baku (*slang/alay*) $\rightarrow$ kata baku | Normalisasi ejaan teks |
| `abusive.csv` | **125 kata** (< 0,01 MB) | Leksikon kata kasar berbahasa Indonesia | Ekstraksi fitur `abusive_lexicon_count` |

**Struktur Variabel & Pencegahan Target Leakage:**
- **Input Mentah ($X_{raw}$):** Kolom `Tweet` (identitas akun dan tautan sudah dianonimkan menjadi token `USER` dan `URL`).
- **Target Utama ($Y$):** Kolom `HS` (`1` = *Hate Speech*, `0` = *Non-Hate Speech*).
- **Kolom Konteks Non-Fitur (11 kolom):** `Abusive`, `HS_Individual`, `HS_Group`, `HS_Religion`, `HS_Race`, `HS_Physical`, `HS_Gender`, `HS_Other`, `HS_Weak`, `HS_Moderate`, dan `HS_Strong`. Seluruh kolom ini **dilarang** masuk ke fitur prediktor $X$ karena diturunkan dari anotasi yang sama dengan `HS` (mencegah *target leakage*), dan hanya dipakai untuk EDA serta *error analysis*.

**Temuan Kualitas Data:**
- **Missing values:** `0` sel kosong pada seluruh 13 kolom awal.
- **Label bertentangan:** Ditemukan **8 cuitan (28 baris)** dengan teks identik tetapi label `HS` berbeda $\rightarrow$ seluruhnya dibuang.
- **Duplikat exact:** Ditemukan **146 baris** duplikat teks identik (126 baris tersisa setelah pembuangan label konflik) $\rightarrow$ dibuang sebelum pembagian data agar tidak bocor ke *validation/test*.
- **Dokumen kosong pasca-cleaning:** **7 baris** hanya berisi emoji/simbol/token anonim sehingga menjadi kosong setelah pembersihan $\rightarrow$ dibuang, menyisakan **13.008 baris bersih**.
- **Outlier panjang teks:** 24 baris (0,18%) berada di atas batas IQR (292 karakter, maks 561 karakter); dipertahankan karena narasi ujaran kebencian kerap berbentuk kalimat panjang dan ditangani lewat *scaling* / pembatasan `max_length=128`.

### 2.2 Exploratory Data Analysis (EDA)

Lima temuan utama dari eksplorasi data pada [`01_learning_problem_eda.ipynb`](notebooks/01_learning_problem_eda.ipynb) dan [`bab4-bab5-data-preparation.md`](docs/bab4-bab5-data-preparation.md):

1. **Distribusi Kelas Target (`HS`):** Dari 13.169 data awal, terdapat **7.608 Non-HS (57,77%)** dan **5.561 HS (42,23%)** (rasio **1,37 : 1**, tergolong *imbalance* ringan). Karena *baseline* tebak mayoritas sudah mencapai akurasi 57,8%, evaluasi wajib memakai **Macro F1-Score** dan **Precision Kelas 1**.
2. **Distribusi Panjang Teks per Kelas:** Rata-rata cuitan `HS=1` lebih pendek (**102,2 karakter**, median 94) dibandingkan `HS=0` (**123,0 karakter**, median 107,5). Ujaran kebencian cenderung berupa ejekan singkat, sedangkan non-HS lebih banyak memuat penjelasan/argumen.
3. **Kata Tersering & Kepadatan Kata Kasar:** Kata paling dominan pada `HS=1` banyak berasal dari kosakata polarisasi identitas & politik (*jokowi, presiden, cebong, partai, komunis, rakyat, cina*), sedangkan hanya **11,4%** token kelas HS berasal dari `abusive.csv` (`Non-HS`: 6,2%). Artinya, deteksi ujaran kebencian tidak cukup mengandalkan daftar kata kasar saja dan membutuhkan pemahaman konteks.
4. **Rasio Huruf Kapital (`caps_ratio`):** Cuitan `HS=1` memiliki rata-rata rasio huruf kapital lebih tinggi (**0,155**, median 0,104) dibanding `HS=0` (**0,113**, median 0,073), mengindikasikan ekspresi emosi tinggi ("teriakan").
5. **Proporsi Hate Speech pada Topik Pemerintahan (`is_gov`):** Sebanyak **4.201 cuitan (31,9%)** memuat kata kunci pemerintahan/politik dengan proporsi `HS=1` mencapai **57,61%**, jauh lebih tinggi dibanding cuitan non-pemerintahan (**35,02%**). Kolom `is_gov` hanya dipakai untuk audit subgrup SDG 16 agar model tidak bias menganggap semua topik politik sebagai kebencian.

![Distribusi Kelas dan Topik Pemerintahan](docs/figures/fig1_eda_distribusi_dan_topik.png)

![Perbandingan Fitur Gaya Penulisan per Kelas](docs/figures/fig2_eda_gaya_penulisan.png)

### 2.3 Persiapan Data dan Pembagian Dataset

Data bersih (**13.008 baris**) dibagi secara *stratified* (`random_state=42`) sebelum transformasi statistik apa pun:

| Split | Jumlah data | Proporsi HS |
|---|---:|---:|
| Train | 9.105 | 42,26% |
| Validation | 1.951 | 42,23% |
| Test | 1.952 | 42,26% |

Prapemrosesan menghasilkan dua variasi teks: `text_clean_lexical` (stopword Sastrawi dihapus kecuali 7 kata negasi penting: *tidak, bukan, jangan, belum, tak, tiada, tanpa*) untuk model TF-IDF, serta `text_clean_contextual` (stopword dipertahankan utuh) untuk IndoBERT. Enam fitur gaya penulisan (`char_length`, `word_count`, `caps_ratio`, `exclamation_count`, `user_mention_count`, `abusive_lexicon_count`) diekstrak dari teks mentah sebelum pembersihan. Seluruh `TfidfVectorizer`, `TruncatedSVD`, dan `StandardScaler` hanya di-*fit* pada Train Set untuk menjamin *zero data leakage*.

Dokumentasi: [Bab 4–5 — Data Understanding & Data Preparation](docs/bab4-bab5-data-preparation.md).

## 3. Model yang Dikembangkan dan Parameter Model

### 3.1 Model 1 — Baseline: Logistic Regression + TF-IDF

Model linear ini menggunakan representasi matriks jarang TF-IDF unigram–bigram dari `text_clean_lexical`. Tuning memakai `GridSearchCV` dengan *5-fold stratified cross-validation* pada Train Set (`24` kandidat $\times$ `5` fold = `120` *fits*).

| Komponen | Parameter Awal (Minggu 3) | Search Space Tuning | Parameter Terbaik (Minggu 13) |
| :--- | :--- | :--- | :--- |
| **TF-IDF** | `ngram_range=(1,2)`, `max_features=5000`, `min_df=2`, `sublinear_tf=True` | `ngram_range`: `[(1,1), (1,2)]`<br>`max_features`: `[5000, 10000, 15000]` | **`ngram_range=(1,2)`**, **`max_features=10000`**, `min_df=2`, `sublinear_tf=True` |
| **LogisticRegression** | `penalty='l2'`, `C=1.0`, `class_weight='balanced'`, `solver='lbfgs'`, `max_iter=1000` | `C`: `[0.5, 1.0, 2.0, 5.0]` | **`C=2.0`**, `penalty='l2'`, `class_weight='balanced'`, `solver='lbfgs'` |

### 3.2 Model 2 — Advanced: XGBoost + TruncatedSVD + Fitur Gaya

Model ansambel pohon non-linear ini menggabungkan komponen TruncatedSVD dari TF-IDF dengan 6 fitur gaya penulisan ternormalisasi (`StandardScaler`). Tuning memakai `RandomizedSearchCV` 5-fold pada Train Set disertai *early stopping* untuk mengontrol *overfitting*.

| Komponen | Parameter Awal (Minggu 3) | Parameter Terbaik (Minggu 13) |
| :--- | :--- | :--- |
| **Fitur Input** | `TruncatedSVD(100)` + 6 fitur gaya (**106 fitur**) | **`TruncatedSVD(200)`** + 6 fitur gaya (**206 fitur**) |
| **XGBClassifier** | `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `scale_pos_weight=1.3662`, `early_stopping=False` | `n_estimators=500` (*early stopping* berhenti di **iterasi 327**), **`max_depth=8`**, **`learning_rate=0.03`**, **`subsample=0.9`**, **`colsample_bytree=0.8`**, `min_child_weight=1`, `reg_alpha=0.0`, **`reg_lambda=2.0`**, `scale_pos_weight=1.3662` |

### 3.3 Model 3 — Deep Learning: Fine-Tuning IndoBERT

Model menggunakan arsitektur Transformer pra-latih `indobenchmark/indobert-base-p1` (12 *encoder layers*, 12 *attention heads*, `hidden_size=768`, **124.442.882 parameter** seluruhnya *trainable*) dengan input `text_clean_contextual`.

| Komponen | Sebelum Tuning (Baseline DL) | Sesudah Tuning (Tuned DL) |
| :--- | :--- | :--- |
| **Tokenisasi** | `max_length=128`, `padding='max_length'` | `max_length=128`, `padding='max_length'` |
| **Learning Rate** | `5e-5` (default standar) | **`3e-5`** (terbaik dari uji `[2e-5, 3e-5]`) |
| **Optimizer & Regularisasi** | `AdamW`, `weight_decay=0.0` (tanpa clipping) | `AdamW`, **`weight_decay=0.01`**, *gradient clipping* `max_norm=1.0` |
| **Scheduler** | Tanpa *warmup scheduler* | **`linear_schedule_with_warmup`** (10% *warmup steps*) |
| **Loss Function** | `CrossEntropyLoss()` (tanpa `class_weight`) | **`CrossEntropyLoss(weight=[0.866, 1.183])`** |
| **Batch Size & Epoch** | `batch_size=32`, `epochs=2` | **`batch_size=16`** (train) / `32` (val), **`epochs=4`** (*best checkpoint*) |

Notebook eksperimen: [IndoBERT baseline (sebelum tuning)](notebooks/03_model_design_dl.ipynb) dan [fine-tuning IndoBERT](notebooks/05_tuning_indobert_dl.ipynb).

### 3.4 Parameter Paling Berpengaruh per Model

1. **Model 1 (Baseline Logistic Regression):**
   - **`tfidf__max_features` (`5000` $\rightarrow$ `10000`) & `tfidf__ngram_range=(1, 2)`:** Memperluas kosakata menjadi 10.000 fitur beserta pasangan bigram meningkatkan Recall HS (`0,8167` $\rightarrow$ `0,8277`) dan ROC-AUC (`0,9168` $\rightarrow$ `0,9207`). Bigram sangat krusial membedakan konteks formal dari hujatan (misal bigram `presiden jokowi` berkoefisien negatif `-2,48` vs unigram `jokowi` `+4,03`).
   - **Decision Threshold ($\tau$) & `clf__C`:** Pergeseran $\tau$ dari `0,50` ke `0,60` menjadi tuas paling efektif untuk menaikkan Precision HS dari `0,8119` menjadi **`0,8693`**.
2. **Model 2 (Advanced XGBoost):**
   - **`n_components` pada `TruncatedSVD` (`100` $\rightarrow$ `200`):** Pada konfigurasi awal, 100 komponen hanya menangkap `23,45%` varians TF-IDF sehingga skornya kalah dari Baseline. Menaikkan ke 200 komponen memberi dampak lonjakan terbesar (**+1,02%** Macro F1).
   - **`learning_rate=0.03` + `early_stopping` (berhenti di iterasi 327) + `reg_lambda=2.0`:** Menahan *overfitting* pohon ber-`max_depth=8` sekaligus menaikkan PR-AUC ke `0,8900`. Dari sisi fitur gaya penulisan, 3 fitur masuk Top 8 *feature importance*: `abusive_lexicon_count` (peringkat #3, gain `0,0181`), `user_mention_count` (#5, `0,0147`), dan `char_length` (#8, `0,0117`).
3. **Model 3 (Deep Learning IndoBERT):**
   - **Representasi Kontekstual Pra-latih & `learning_rate=3e-5`:** Kemampuan *self-attention* dua arah menangkap makna kata negasi dan sindiran politik yang terlewat oleh TF-IDF/SVD, melesatkan Macro F1 ke **`0,8788`** dan menekan *False Negative* hingga tinggal `98` kasus. Pemilihan `lr=3e-5` memberikan konvergensi lebih optimal dibanding `2e-5` dalam 4 *epoch*.

![Top 12 Feature Importance XGBoost Tuned](docs/figures/fig5_feature_importance_xgboost.png)

## 4. Hasil Evaluasi Validation Set (Sebelum vs Sesudah Tuning)

Semua hasil pada dua tabel berikut diukur pada **1.951 sampel validation** pada threshold default 0,50, dirangkum dari artefak metrik proyek ([rekap hasil](results/metrics_summary.csv)).

### 4.1 Tabel Validation Set — Sebelum Tuning

| Model | Konfigurasi Awal | Macro F1 | Precision HS | Recall HS | F1 HS | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + TF-IDF | `max_features=5000`, `C=1.0` | 0,8414 | 0,8167 | 0,8167 | 0,8167 | 0,9168 | 0,8794 |
| XGBoost + SVD + fitur gaya | `SVD(100)`, `n_estimators=100`, `lr=0.1` | 0,8222 | 0,8055 | 0,7791 | 0,7921 | 0,9034 | 0,8806 |
| **IndoBERT** | `lr=5e-5`, `batch=32`, `2 epoch`, tanpa `class_weight` | **0,8645** | **0,8632** | **0,8192** | **0,8406** | **0,9384** | **0,9165** |

### 4.2 Tabel Validation Set — Sesudah Tuning

| Model | Konfigurasi Terbaik | Macro F1 | Precision HS | Recall HS | F1 HS | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + TF-IDF | `max_features=10000`, `C=2.0` | 0,8428 | 0,8119 | 0,8277 | 0,8197 | 0,9207 | 0,8842 |
| XGBoost + SVD-200 + fitur gaya | `SVD(200)`, `iter=327`, `depth=8`, `lr=0.03` | 0,8324 | 0,8229 | 0,7840 | 0,8030 | 0,9106 | 0,8900 |
| **IndoBERT** | `lr=3e-5`, `batch=16`, `4 epoch`, `class_weight` + *warmup* | **0,8788** | **0,8442** | **0,8811** | **0,8622** | **0,9443** | **0,9250** |

Perbandingan sebelum vs sesudah tuning pada IndoBERT menunjukkan *trade-off* yang jelas: sebelum tuning (tanpa `class_weight`, `lr=5e-5`, 2 epoch), model lebih konservatif sehingga **Precision HS sudah mencapai 0,8632** (`TN=1.020, FP=107`), namun melewatkan cukup banyak ujaran kebencian (`FN=149`, Recall HS `0,8192`). Setelah tuning (`lr=3e-5`, `class_weight`, *warmup*, `weight_decay=0.01`, 4 epoch), **Recall HS melonjak +6,19%** ke **0,8811** (`FN` turun dari 149 menjadi 98), mengangkat **Macro F1** dari **0,8645** menjadi **0,8788** serta **ROC-AUC** menjadi **0,9443**.

![Perbandingan Sebelum vs Sesudah Tuning Ketiga Model](docs/figures/fig3_perbandingan_sebelum_sesudah_tuning.png)

![Confusion Matrix Ketiga Model Sesudah Tuning](docs/figures/fig4_confusion_matrix_3_model.png)

IndoBERT mencatat performa terbaik pada Macro F1, Recall HS, ROC-AUC, dan PR-AUC. Pada threshold default, confusion matrix IndoBERT adalah **TN=993, FP=134, FN=98, TP=726**. Ini berarti masih terdapat 134 contoh Non-HS yang salah ditandai sebagai HS dan 98 contoh HS yang tidak terdeteksi.

Untuk memperhatikan risiko salah mengklasifikasikan kritik yang sah sebagai ujaran kebencian, threshold juga dieksplorasi pada model klasik:

- Logistic Regression pada threshold 0,60: precision HS **0,8693**, Macro F1 0,8365, dan recall HS 0,7427.
- XGBoost pada threshold 0,55: precision HS **0,8525**, Macro F1 0,8294, dan recall HS 0,7403.
- Untuk IndoBERT, notebook menyediakan evaluasi beberapa threshold. Ringkasan metrik tersimpan hanya melaporkan threshold default; nilai threshold alternatif belum disertakan dalam artefak hasil, sehingga pencapaian target precision IndoBERT belum dapat diklaim.

Metrik model tersedia dalam [rekap hasil](results/metrics_summary.csv) serta berkas [Logistic Regression tuned](results/baseline_tuned_val_metrics.json), [XGBoost tuned](results/advanced_tuned_val_metrics.json), dan [IndoBERT](results/dl_indobert_val_metrics.json).

## 5. Status Pencapaian

| Area | Status | Catatan |
|---|---|---|
| Data understanding dan EDA | Selesai | Profil data, distribusi kelas, kualitas data, serta visualisasi tercatat pada notebook dan laporan Bab 4. |
| Data preparation | Selesai | Cleaning, normalisasi, fitur turunan, split stratified, dan pencegahan leakage didokumentasikan pada Bab 5. |
| Baseline Logistic Regression | Selesai | Evaluasi awal, tuning, analisis koefisien, dan eksperimen threshold tersedia. |
| Advanced XGBoost | Selesai | Eksperimen representasi fitur, tuning, *early stopping*, dan analisis hasil tersedia. |
| IndoBERT | Selesai untuk eksperimen validation | Fine-tuning serta evaluasi validation tersedia; hasilnya paling baik pada Macro F1. |
| Evaluasi test final | Belum dilakukan | Test set tetap disegel untuk mencegah bias pemilihan model. |
| Audit error dan threshold final IndoBERT | Perlu dilengkapi | Ringkasan threshold alternatif dan analisis kesalahan IndoBERT belum tercatat pada artefak ringkasan. |

## 6. Kesimpulan Sementara

Eksperimen menunjukkan bahwa IndoBERT merupakan kandidat model terbaik saat ini berdasarkan hasil validation set, dengan Macro F1 sebesar 0,8788. Dua model klasik tetap berguna sebagai pembanding: Logistic Regression memberikan baseline yang kuat dan interpretable, sedangkan XGBoost memberikan pendekatan non-linear dengan fitur teks tereduksi dan gaya penulisan.

Hasil ini masih bersifat **sementara** karena pemilihan model dan threshold dilakukan berdasarkan validation set. Selain itu, precision IndoBERT pada threshold default belum mencapai target 0,85. Evaluasi pada test set diperlukan setelah konfigurasi model dan threshold ditetapkan, dan hasil tersebut harus dilaporkan sebagai evaluasi final yang terpisah.

## 7. Pekerjaan Berikutnya

1. Lengkapi tabel evaluasi threshold IndoBERT dan pilih operating point dengan mempertimbangkan precision serta recall.
2. Dokumentasikan *error analysis* IndoBERT, khususnya false positive pada kritik/opini publik dan false negative pada ujaran kebencian implisit.
3. Tetapkan model dan threshold menggunakan validation set, tanpa membuka test set selama proses pemilihan.
4. Jalankan evaluasi satu kali pada test set untuk pelaporan performa final.
5. Sinkronkan hasil test final ke laporan Bab 6 dan rekap metrik; jelaskan keterbatasan dataset dan potensi bias model.

## Referensi dan Artefak Utama

- [Dokumentasi Bab 4–5](docs/bab4-bab5-data-preparation.md)
- [Bab 6 — Model Design](docs/bab6-model-design.md)
- [Bab 6 — Tuning dan IndoBERT](docs/bab6-tuning-and-dl-design.md)
- [Notebook fine-tuning IndoBERT](notebooks/05_tuning_indobert_dl.ipynb)
- [Rekap metrik validation](results/metrics_summary.csv)
