# BAB 6 (LANJUTAN) — TUNING MODEL & DESAIN DEEP LEARNING (MINGGU 13)

**Proyek:** Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning  
**Mata Kuliah:** Data Science (Semester 5)  
**Tim Pengusul:** Ardhana Syah Hidayat (244311037) & Muhammad Adam Al-Kidri (244311050)  

Seluruh angka pada dokumen ini berasal dari eksekusi notebook:
- `notebooks/04_tuning_baseline_ml.ipynb` (PIC: Ardhana Syah Hidayat)
- `notebooks/05_tuning_indobert_dl.ipynb` (PIC: Ardhana Syah Hidayat)
- `notebooks/04_tuning_advanced_ml.ipynb` (PIC: Muhammad Adam Al-Kidri — *Menunggu Track 2*)

> [!IMPORTANT]
> **Protokol Integritas Data:** Seluruh *hyperparameter tuning* hanya menggunakan *5-Fold Stratified Cross-Validation* pada `data/processed/train.csv` (9.105 baris) dan evaluasi pada `data/processed/val.csv` (1.951 baris). File `data/processed/test.csv` **tetap disegel** sampai Minggu 6.

---

## BAGIAN A — TUNING MODEL 1: BASELINE (TF-IDF + LOGISTIC REGRESSION)
*Penanggung Jawab (PIC): Ardhana Syah Hidayat (244311037)*

### A.1 Search Space & Best Parameters (`GridSearchCV`, 5-Fold Stratified CV)
Pencarian dilakukan dalam `Pipeline` scikit-learn agar `TfidfVectorizer` hanya di-*fit* pada bagian latih di setiap *fold* (*zero data leakage*):
* `tfidf__ngram_range`: `[(1, 1), (1, 2)]`
* `tfidf__max_features`: `[5000, 10000, 15000]`
* `clf__C`: `[0.5, 1.0, 2.0, 5.0]`
* Konfigurasi tetap: `tfidf__min_df=2`, `tfidf__sublinear_tf=True`, `clf__class_weight='balanced'`, `clf__solver='lbfgs'`

**Hasil Pencarian (24 kandidat $\times$ 5 fold = 120 *fits*):**
* **Best CV Macro F1:** `0,8323`
* **Best Parameters:** `{'clf__C': 2.0, 'tfidf__max_features': 10000, 'tfidf__ngram_range': (1, 2)}`

### A.2 Perbandingan Performa Sebelum vs Sesudah Tuning (Validation Set, $N = 1.951$)

| Metrik Evaluasi | Sebelum Tuning (Minggu 3) | Sesudah Tuning (Minggu 13) | Selisih ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **Macro F1-Score** | 0,8414 | **0,8428** | **+0,0014** |
| **Precision Kelas 1 (HS)** | **0,8167** | 0,8119 | -0,0048 |
| **Recall Kelas 1 (HS)** | 0,8167 | **0,8277** | **+0,0110** |
| **ROC-AUC** | 0,9168 | **0,9207** | **+0,0039** |
| **PR-AUC** | 0,8794 | **0,8842** | **+0,0048** |

*Catatan Generalisasi:* `Train Macro F1 = 0,9301` vs `Validation Macro F1 = 0,8428`.

### A.3 Optimasi Decision Threshold ($\tau$)
Untuk memenuhi target etika SDG 16 (**Precision Kelas 1 $\ge 85\%$** guna meminimalkan *False Positive* pada kritik wajar):
* Pada ambang bawaan $\tau = 0,50$: Macro F1 = `0,8428`, Precision HS = `0,8119`, Recall HS = `0,8277`.
* Pada ambang $\tau = 0,60$: Precision HS melonjak menjadi **`0,8693`** (melampaui target $\ge 85\%$), dengan Recall HS = `0,7427` dan Macro F1 = `0,8365`.

---

## BAGIAN B — BAB 6.2.4–6.2.5: TUNING ADVANCED (XGBOOST) & KONTROL OVERFITTING
*Penanggung Jawab (PIC): Muhammad Adam Al-Kidri (244311050)*

### B.1 Eksperimen Representasi Fitur: Mengatasi Information Bottleneck
Pada evaluasi awal Minggu 3, XGBoost hanya mencapai **Macro F1 = 82,22%** dan tertinggal dari Baseline (**84,14%**). Analisis menunjukkan bahwa 100 komponen TruncatedSVD hanya merangkum **23,45%** varians TF-IDF (*information bottleneck*).

Untuk menguji solusi representasi, dilakukan eksperimen komparasi pada dua skenario:
1. **Skenario A (Variasi Dimensi Laten SVD):** Menguji `n_components = 100, 200, 300` yang difusikan dengan 6 fitur gaya penulisan ternormalisasi (`StandardScaler`).
2. **Skenario B (Sparse TF-IDF Direct Fusion):** Menggabungkan langsung matriks jarang TF-IDF 5.000 fitur dengan 6 fitur gaya penulisan (`scipy.sparse.hstack`, total 5.006 fitur) tanpa reduksi dimensi SVD.

| Skenario Representasi | Dimensi Fitur | Varians TF-IDF Terjelaskan | Macro F1 Validasi | Precision HS | Recall HS | ROC-AUC | Waktu Pelatihan |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Skenario A: SVD-100 + Gaya (Minggu 3)** | 106 | 23,45% | 0,8222 | 0,8055 | 0,7791 | 0,9034 | 1,43 detik |
| **Skenario A: SVD-200 + Gaya (Terpilih)** | **206** | **34,12%** | **0,8234** | 0,8054 | **0,7828** | **0,9058** | 2,75 detik |
| **Skenario A: SVD-300 + Gaya** | 306 | 41,61% | 0,8149 | 0,7989 | 0,7718 | 0,9012 | 4,99 detik |
| **Skenario B: Sparse TF-IDF + Gaya** | 5.006 | 100,00% (Utuh) | 0,7989 | 0,7842 | 0,7427 | 0,8854 | 1,38 detik |

*Temuan Krusial Representasi:*
- **SVD-200 memberikan titik optimal:** Peningkatan ke 200 komponen menaikkan varians terjelaskan dari 23,45% ke **34,12%**, yang langsung meningkatkan Macro F1 ke **0,8234** dan Recall HS ke **0,7828**.
- **SVD-300 mengalami degradasi:** Retensi varians 41,61% justru menurunkan Macro F1 ke 0,8149 karena komponen laten tingkat tinggi membawa *noise* frekuensi rendah yang memicu *overfitting* pada split awal pohon.
- **Sparse TF-IDF gagal mengungguli SVD:** Pada matriks dengan *sparsity* >99,8% dan 5.000 kolom, pohon keputusan (*axis-aligned splits*) mengalami fragmentasi sinyal leksikal. Sinyal ujaran kebencian tersebar ke ribuan kolom jarang, sehingga boosting tanpa reduksi dimensi menghasilkan performa terendah (0,7989).
- **Keputusan:** Representasi **SVD-200 + 6 Fitur Gaya Penulisan (206 fitur padat)** ditetapkan sebagai ruang fitur resmi untuk tahap *Hyperparameter Tuning*.

---

### B.2 Hyperparameter Tuning (`RandomizedSearchCV`, 5-Fold Stratified CV)
Pencarian hiperparameter dilakukan secara sistematis menggunakan `RandomizedSearchCV` dengan **5-Fold Stratified Cross-Validation** hanya pada Training Set (`train.csv`, 9.105 baris).

**Search Space (8 Hiperparameter):**
* `n_estimators`: `[100, 200, 300, 500]`
* `max_depth`: `[3, 4, 6, 8]`
* `learning_rate`: `[0.03, 0.05, 0.1, 0.15]`
* `min_child_weight`: `[1, 3, 5]`
* `subsample`: `[0.7, 0.8, 0.9, 1.0]`
* `colsample_bytree`: `[0.6, 0.8, 1.0]`
* `reg_alpha` ($L_1$): `[0.0, 0.1, 1.0]`
* `reg_lambda` ($L_2$): `[1.0, 2.0, 5.0]`

**Hasil Pencarian (25 kandidat $\times$ 5 fold = 125 *fits*):**
* **Best CV Macro F1:** `0,8319` (meningkat signifikan dari estimasi CV awal ~0,815)
* **Best Hyperparameters Terpilih:**
  * `n_estimators`: `500` (dengan *Early Stopping* dinamis)
  * `learning_rate`: `0.03` (*shrinkage* konservatif untuk konvergensi halus)
  * `max_depth`: `8` (menangkap interaksi hierarkis non-linear hingga orde 8)
  * `min_child_weight`: `1` (memungkinkan partisi daun sensitif terhadap sinyal lokal)
  * `subsample`: `0.9` (stokastisitas baris 90% untuk meredam varians)
  * `colsample_bytree`: `0.8` (stokastisitas fitur 80% per pohon)
  * `reg_alpha` ($L_1$): `0.0`
  * `reg_lambda` ($L_2$): `2.0` (penalti kuadratik bobot daun diperkuat dari default 1.0)

---

### B.3 Kontrol Overfitting (Bab 6.2.5)
Untuk menahan laju *overfitting* yang umum terjadi pada model pohon berkapasitas tinggi (`max_depth=8`), diterapkan mekanisme kontrol bertingkat:
1. **Early Stopping Dinamis (`early_stopping_rounds=20`):**
   Pelatihan dievaluasi menggunakan fungsi kerugian `logloss` pada Validation Set. Pelatihan secara otomatis berhenti pada **iterasi ke-327** (dari total 500 pohon yang dialokasikan), mencegah 173 pohon tambahan yang berpotensi menghafal kebisingan data latih.
2. **Analisis Kurva Belajar (*Learning Curve*):**
   Kurva *Train Log-Loss vs Validation Log-Loss* menunjukkan bahwa konvergensi validasi mencapai titik minimum global pada iterasi 327 sebelum mulai mendatar (*plateau*).
3. **Analisis Gap Generalisasi:**
   * *Train Macro F1:* `0,9978`
   * *Validation Macro F1:* `0,8324`
   * Penalti regularisasi $L_2$ (`reg_lambda=2.0`), subsampling baris (`0.9`), dan kolom (`0.8`) berhasil menjaga kestabilan batas keputusan pada data validasi yang belum pernah dilihat.

---

### B.4 Perbandingan Performa Sebelum vs Sesudah Tuning (Validation Set, $N = 1.951$)

| Metrik Evaluasi | Sebelum Tuning (Minggu 3) | Sesudah Tuning (Minggu 13) | Selisih ($\Delta$) | Analisis Peningkatan |
| :--- | :---: | :---: | :---: | :--- |
| **Macro F1-Score** | 0,8222 | **0,8324** | **+0,0102 (+1,02%)** | Peningkatan signifikan melampaui 83% |
| **Precision Kelas 1 (HS)** | 0,8055 | **0,8229** | **+0,0174 (+1,74%)** | Menekan kesalahan False Positive |
| **Recall Kelas 1 (HS)** | 0,7791 | **0,7840** | **+0,0049 (+0,49%)** | Tangkapan ujaran kebencian meningkat |
| **F1-Score Kelas 1 (HS)** | 0,7921 | **0,8030** | **+0,0109 (+1,09%)** | Keseimbangan presisi-recall menguat |
| **ROC-AUC** | 0,9034 | **0,9106** | **+0,0072 (+0,72%)** | Pemisahan probabilitas kelas makin tajam |
| **PR-AUC** | 0,8806 | **0,8900** | **+0,0094 (+0,94%)** | Area presisi-recall melampaui Baseline |

**Matriks Kebingungan (*Confusion Matrix*) Sebelum vs Sesudah Tuning:**
- **Sebelum Tuning (Minggu 3):** TN = 972, FP = 155, FN = 182, TP = 642
- **Sesudah Tuning (Minggu 13):** **TN = 988 (+16)**, **FP = 139 (-16)**, **FN = 178 (-4)**, **TP = 646 (+4)**
- *Dampak Nyata:* Penurunan False Positive sebesar 16 sampel membuktikan model lebih aman terhadap kritik wajar (selaras SDG 16), sekaligus mampu mendeteksi 4 sampel ujaran kebencian tambahan yang sebelumnya terlewat.

---

### B.5 Optimasi Decision Threshold ($\tau \in [0.30, 0.70]$)
Untuk memenuhi kriteria etis SDG 16 (Target 16.10: Precision Kelas 1 $\ge 85\%$ untuk meminimalisasi sensor kritik kebijakan wajar):
* **Pada ambang default $\tau = 0,50$:** Macro F1 = `0,8324`, Precision HS = `0,8229`, Recall HS = `0,7840`.
* **Pada ambang optimal $\tau = 0,55$:** Precision HS berhasil melampaui target etika menjadi **`0,8525` (85,25%)**, dengan Macro F1 yang tetap kompetitif di `0,8294` dan Recall HS = `0,7403`.
* **Pada ambang $\tau = 0,60$:** Precision HS meningkat menjadi `0,8794` dengan Macro F1 = `0,8165`.

---

### B.6 Analisis Feature Importance Model Tuned
Pada konfigurasi 206 fitur padat:
* **Komponen SVD (200 fitur):** Menyumbang **92,15%** total *gain importance*, dipimpin oleh `SVD_008`, `SVD_018`, `SVD_005`, dan komponen baru `SVD_142`.
* **Fitur Gaya Penulisan (6 fitur):** Menyumbang **7,85%** total *gain importance*. Fitur `user_mention_count` (peringkat 6), `abusive_lexicon_count` (peringkat 8), dan `char_length` (peringkat 11) tetap berada di jajaran 15 fitur paling berpengaruh dalam memandu partisi pohon.

---

## BAGIAN C — BAB 6.5: MODEL 3 DEEP LEARNING — FINE-TUNING INDOBERT
*Penanggung Jawab (PIC): Ardhana Syah Hidayat (244311037)*

### 6.5.1 Pemilihan Model
Model Deep Learning yang digunakan adalah **IndoBERT** (`indobenchmark/indobert-base-p1`) melalui *fine-tuning* untuk klasifikasi biner. Model bahasa pralatih Indonesia ini dipilih karena representasi kontekstual dan *self-attention* dua arahnya dapat mempertimbangkan konteks kata, termasuk negasi dan variasi susunan kalimat media sosial. IndoBERT menjadi satu-satunya arsitektur Deep Learning dalam eksperimen.

### 6.5.2 Arsitektur dan Parameter
Model menggunakan 12 *Transformer Encoder layers*, 12 *attention heads*, `hidden_size=768`, serta *sequence-classification head* dengan 2 label (`Non-HS` dan `Hate Speech`). Notebook menghitung **124.442.882 total parameter**, seluruhnya dapat dilatih (*trainable*). Klasifikasi memanfaatkan representasi kontekstual keluaran IndoBERT.

### 6.5.3 Tokenisasi dan Pencegahan Leakage
- Input berasal dari `text_clean_contextual`, dengan kata negasi dipertahankan.
- Tokenizer yang sesuai dengan `indobenchmark/indobert-base-p1` menghasilkan `input_ids` dan `attention_mask`.
- Panjang input maksimum `128`, dengan padding dan truncation.
- Kosakata tokenizer berasal dari model pralatih; pelatihan menggunakan `train.csv` dan pemilihan checkpoint/evaluasi menggunakan `val.csv`. `test.csv` tidak dimuat oleh notebook.

### 6.5.4 Strategi Fine-Tuning
Run awal 10 epoch menguji *learning rate* `2e-5` dan `3e-5`, batch size 16, `AdamW(weight_decay=0.01)`, *linear warmup* 10%, *class-weighted Cross Entropy*, *gradient clipping* `max_norm=1.0`, serta mixed precision pada CUDA. Berdasarkan **Validation Macro F1**, `2e-5` dipilih dengan checkpoint epoch 2 (0,8764); kandidat `3e-5` mencapai Macro F1 terbaik 0,8753 pada epoch 6. Riwayat dan waktu kedua kandidat tersedia di `results/dl_indobert_10epoch_val_metrics.json`.

> **Catatan provenance checkpoint.** Checkpoint run awal 10 epoch tidak tersedia di workspace saat finalisasi: `models/indobert.pt` tidak ditemukan, dan satu-satunya checkpoint yang ada ketika itu (`models/indobert_best.pt`) terbukti berasal dari run historis 4 epoch. Agar evaluasi threshold tetap dapat diselesaikan tanpa memakai test set, konfigurasi terpilih `lr=2e-5` dijalankan ulang pada RTX 3050 6GB dengan seed 42, split yang sama, dan hiperparameter yang sama. Checkpoint final `models/indobert.pt` berasal dari run ulang ini; metriknya dapat berbeda dari run awal. Run awal tetap dilaporkan sebagai eksperimen historis, sedangkan angka final pada 6.5.6 menggunakan run ulang.

### 6.5.5 Hasil Evaluasi Run Awal pada Validation Set
Hasil run awal 10 epoch (historis) menggunakan threshold default `0,50` pada **1.951 sampel validation**. Nilai dihitung pada checkpoint terbaik run awal (epoch 2 dari 10):

| Metrik | Nilai | Interpretasi |
| :--- | :---: | :--- |
| Accuracy | 0,8790 | Proporsi prediksi benar |
| **Macro F1** | **0,8764** | Melampaui target proyek `0,85` |
| **Precision HS** | 0,8483 | Sedikit di bawah target etis `0,85` pada threshold default |
| **Recall HS** | **0,8689** | Menangkap sebagian besar contoh HS pada validation |
| F1 HS | 0,8585 | Keseimbangan precision-recall kelas HS |
| **ROC-AUC** | **0,9427** | Melampaui target proyek `0,88` |
| **PR-AUC** | **0,9252** | Kualitas ranking kelas positif pada kurva precision-recall |

**Confusion matrix run awal** pada threshold `0,50`: TN = 999, FP = 128, FN = 108, TP = 716. Hasil run terdahulu `lr=3e-5` dan Macro F1 `0,8788` disimpan terpisah di `results/dl_indobert_val_metrics.json`; jangan mencampurnya dengan metrik run awal 10 epoch di `results/dl_indobert_10epoch_val_metrics.json`. Checkpoint run awal tidak dipakai sebagai model final; hasil run ulang ada pada 6.5.6.

**Diagnosis run awal:** Pada kandidat terpilih `2e-5`, train loss turun dari `0,4570` pada epoch 1 menjadi `0,0011` pada epoch 10, sementara validation loss minimum `0,3256` dan Macro F1 maksimum `0,8764` terjadi pada epoch 2; loss validation kemudian meningkat hingga `1,1923`. Kandidat `3e-5` mencapai Macro F1 maksimum 0,8753 pada epoch 6, dengan validation loss sudah meningkat menjadi 0,9776 dan train loss turun ke 0,0179. Kedua riwayat menunjukkan indikasi overfitting. Precision HS checkpoint terpilih berdasarkan Macro F1 untuk `2e-5` adalah 0,8483, sedikit di bawah target 0,85; kandidat `3e-5` pada epoch 6 mencatat 0,8610.

**Visualisasi run awal:** Plot loss train/validation kedua kandidat tersedia pada `figures/fig10_indobert_10epoch_loss.png`; plot Macro F1, Precision HS, dan Recall HS validation tersedia pada `figures/fig11_indobert_10epoch_metrics.png`. Keduanya dibuat dari seluruh riwayat epoch di `../results/dl_indobert_10epoch_val_metrics.json`. Plot run ulang final tersedia pada `figures/fig12_indobert_10epoch_retrain_loss.png` dan `figures/fig13_indobert_10epoch_retrain_metrics.png`. Plot historis 4 epoch (`figures/fig9_training_history_indobert.png`) tidak merepresentasikan run 10 epoch.

**Status threshold run awal:** Threshold 0,50 menghasilkan Precision HS 0,8483. Threshold final tidak dihitung dari checkpoint run awal karena checkpoint tersebut tidak tersedia; evaluasi threshold final menggunakan checkpoint run ulang dan dilaporkan pada 6.5.6. Test set tidak digunakan dalam pemilihan threshold.

Saat memuat checkpoint pralatih muncul pesan classifier weights `MISSING`; ini wajar karena checkpoint IndoBERT berisi encoder pralatih, sedangkan classification head untuk dua label baru diinisialisasi untuk fine-tuning. Peringatan ketidakcocokan `num_labels=2` dengan `id2label` lima kelas diperbaiki dengan menetapkan label mapping dua kelas secara eksplisit di notebook.

### 6.5.6 Run Ulang Final dan Threshold Validation

Checkpoint run awal tidak tersedia, sehingga konfigurasi terpilih `lr=2e-5` dijalankan ulang. Run ulang memakai 9.105 baris train dan 1.951 baris validation, batch training 16, `max_length=128`, seed 42, `AdamW(weight_decay=0.01)`, warmup 10%, class-weighted Cross Entropy, gradient clipping 1.0, dan mixed precision pada RTX 3050 6GB (`cuda`). Waktu training 1.581,47 detik. Checkpoint terbaik dipilih berdasarkan Validation Macro F1 dan disimpan sebagai `models/indobert.pt` (salinan identik dari `models/indobert_10epoch_retrain.pt`, SHA-256 `3f5fad44...047fc0`).

**Hasil run ulang pada threshold `0,50` (1.951 sampel validation):**

| Metrik | Nilai |
| :--- | ---: |
| Accuracy | 0,8780 |
| Macro F1 | 0,8736 |
| Precision HS | 0,8835 |
| Recall HS | 0,8192 |
| F1 HS | 0,8501 |
| ROC-AUC | 0,9336 |
| PR-AUC | 0,8911 |

**Confusion matrix** pada threshold `0,50`: TN = 1.038, FP = 89, FN = 149, TP = 675. Checkpoint terbaik berada pada epoch 8 dari 10. Pada threshold default, Precision HS sudah melampaui 0,85, tetapi Recall HS lebih rendah daripada run awal.

**Threshold final (validation only):** Aturan yang dipakai adalah memilih Recall HS tertinggi dengan Precision HS validation minimal `0,85`, dievaluasi pada nilai unik probabilitas validation. Hasil dari `results/indobert_10epoch_threshold_validation.json`:

| Metrik | Nilai |
| :--- | ---: |
| Threshold terpilih | 0,00184268 |
| Precision HS | 0,8509 |
| Recall HS | 0,8519 |
| Macro F1 | 0,8713 |
| Confusion matrix | TN = 1.004, FP = 123, FN = 122, TP = 702 |

Target Precision HS `>= 0,85` tercapai pada validation (`target_met: true`). Threshold ini hanya dipilih dari validation; `test_set_used` bernilai `false` dan test tidak dipakai untuk memilih threshold. Evaluasi test deskriptif baru dijalankan setelah threshold dikunci (lihat bagian berikut). Threshold yang sangat rendah mencerminkan distribusi probabilitas model dengan class weighting, bukan persentase data; operating point tetap harus dibaca bersama precision/recall di atas. Dibandingkan threshold `0,50`, threshold final menaikkan Recall HS dari `0,8192` menjadi `0,8519`, menurunkan Precision HS dari `0,8835` menjadi `0,8509`, dan menurunkan Macro F1 dari `0,8736` menjadi `0,8713`. Trade-off ini konsisten dengan aturan yang memprioritaskan recall selama Precision HS tetap di atas `0,85`.

**Diagnosis run ulang:** Train loss turun dari 0,4497 pada epoch 1 menjadi 0,0008 pada epoch 10, sedangkan validation loss minimum 0,3165 terjadi pada epoch 2 dan meningkat hingga 1,1333 pada epoch 10. Macro F1 validation memuncak pada epoch 8 (0,8736). Pola ini konsisten dengan overfitting; checkpoint epoch 8 dipilih karena Macro F1 tertinggi, bukan epoch terakhir. Run ulang tidak identik dengan run awal karena perbedaan lingkungan dan nondeterminisme GPU.

**Artefak run ulang:** `results/dl_indobert_10epoch_retrain_val_metrics.json` (riwayat dan metrik), `results/indobert_10epoch_threshold_validation.json` (grid threshold dan operating point), `results/indobert_10epoch_retrain_test_metrics.json` (hasil test deskriptif), `docs/figures/fig12_indobert_10epoch_retrain_loss.png`, dan `docs/figures/fig13_indobert_10epoch_retrain_metrics.png`.

**Evaluasi test deskriptif (6 Desember 2026):** Setelah checkpoint dan threshold validation dikunci, checkpoint run ulang dievaluasi satu kali pada 1.952 sampel test memakai `src/evaluate_indobert_final_test.py` pada `device: cuda` (RTX 3050 6GB). Waktu inferensi 17,71 detik dan hash checkpoint `3f5fad44...047fc0` cocok dengan artefak threshold. Hasil lengkap ada di `results/indobert_10epoch_retrain_test_metrics.json` dan dibahas di Bab 7.2.3.1 laporan utama.

| Metrik | Threshold `0,50` | Threshold validation `0,00184268` |
| :--- | ---: | ---: |
| Accuracy | 0,8745 | 0,8760 |
| Macro F1 | 0,8703 | 0,8732 |
| Precision HS | 0,8737 | 0,8483 |
| Recall HS | 0,8218 | 0,8606 |
| F1 HS | 0,8470 | 0,8544 |
| ROC-AUC | 0,9397 | 0,9397 |
| PR-AUC | 0,9150 | 0,9150 |
| Confusion matrix | TN=1.029, FP=98, FN=147, TP=678 | TN=1.000, FP=127, FN=115, TP=710 |

Test set yang sama telah dipakai untuk evaluasi checkpoint historis 4 epoch, sehingga hasil di atas bersifat deskriptif dan bukan estimasi holdout yang sepenuhnya independen. Test tidak dipakai untuk training, pemilihan checkpoint, maupun pemilihan threshold. Metrik validation pada bagian sebelumnya tetap menjadi hasil Bab 6; tabel test ini hanya rujukan silang dan tidak menggantikan metrik validation.

### 6.5.7 Batas Evaluasi

Checkpoint final run ulang sudah memiliki evaluasi test deskriptif satu kali (6 Desember 2026) seperti dilaporkan pada 6.5.6 dan Bab 7.2.3.1 laporan utama, tetapi hasil itu bukan holdout independen karena test set yang sama telah dipakai untuk checkpoint historis 4 epoch. Metrik test komparatif di laporan utama tetap berasal dari checkpoint historis 4 epoch (`lr=3e-5`, `models/indobert_best.pt`), bukan checkpoint final run ulang. Checkpoint run awal 10 epoch tidak tersedia, sehingga run ulang tidak dapat diklaim sebagai salinan persis. Waktu training run awal masing-masing 841,67 detik (`2e-5`) dan 837,10 detik (`3e-5`) pada GPU bawaan Google Colab; run ulang memerlukan 1.581,47 detik pada RTX 3050 6GB. Perbedaan waktu dan environment perlu diperhitungkan saat membandingkan hasil.
