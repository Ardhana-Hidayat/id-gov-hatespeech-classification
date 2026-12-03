# Laporan Progres Proyek Data Science — 3 Desember 2026

## Identitas Proyek

**Judul:** Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning  
**Mata Kuliah:** Data Science  
**Anggota:** Ardhana Syah Hidayat (244311037) dan Muhammad Adam Al-Kidri (244311050)  
**Fokus laporan:** Progres sampai dengan perancangan dan evaluasi model (Bab 6).

## 1. Ringkasan Eksekutif

Proyek ini membangun model klasifikasi teks biner untuk membedakan ujaran kebencian (*hate speech*, HS=1) dari teks non-hate speech (HS=0) berbahasa Indonesia. Data telah dipahami, dibersihkan, dan dibagi menjadi data latih, validasi, serta uji. Tiga pendekatan telah dieksperimenkan: Logistic Regression sebagai baseline, XGBoost sebagai model advanced, dan fine-tuning IndoBERT sebagai model deep learning.

Pada evaluasi **validation set**, IndoBERT memperoleh hasil tertinggi dengan **Macro F1 0,8788**, **ROC-AUC 0,9443**, dan **PR-AUC 0,9250**. Hasil ini melampaui target proyek untuk Macro F1 (≥0,85) dan ROC-AUC (≥0,88). Namun, precision kelas HS pada threshold default 0,50 adalah **0,8442**, sedikit di bawah target etis 0,85. **Test set belum digunakan**, sehingga angka yang disampaikan bukan hasil evaluasi final.

## 2. Dataset dan Persiapan Data

Dataset yang digunakan adalah *Indonesian Abusive and Hate Speech Twitter Text* dari Ibrohim dan Budi (2019), dengan kamus normalisasi kata tidak baku dan leksikon kata kasar sebagai data pendukung.

- Data mentah terdiri dari **13.169 cuitan** berbahasa Indonesia.
- Distribusi label awal: **7.608 Non-HS (57,77%)** dan **5.561 HS (42,23%)**.
- Data dibagi secara stratified menjadi:

| Split | Jumlah data | Proporsi HS |
|---|---:|---:|
| Train | 9.105 | 42,26% |
| Validation | 1.951 | 42,23% |
| Test | 1.952 | 42,26% |

Prapemrosesan meliputi pembuangan baris dengan label konflik, duplikasi teks, dan teks yang menjadi kosong setelah pembersihan. Teks dinormalisasi menggunakan kamus slang, dengan dua variasi input: `text_clean_lexical` untuk model berbasis TF-IDF dan `text_clean_contextual` untuk IndoBERT agar kata negasi tetap dipertahankan. Fitur gaya penulisan seperti panjang teks, jumlah kata, rasio kapital, tanda baca, mention, dan jumlah kata dalam leksikon kasar juga disiapkan untuk eksperimen XGBoost.

Untuk mencegah *data leakage*, komponen pembelajaran fitur klasik hanya di-*fit* pada data latih; pencarian parameter menggunakan data latih/CV dan evaluasi model menggunakan validation set. Test set dipertahankan untuk evaluasi akhir.

Dokumentasi: [Bab 4–5 — Data Understanding & Data Preparation](docs/bab4-bab5-data-preparation.md).

## 3. Model yang Dikembangkan

### Model 1 — Baseline: Logistic Regression + TF-IDF

Model linear ini menggunakan fitur TF-IDF unigram–bigram. Tuning memakai `GridSearchCV` dengan 5-fold stratified cross-validation pada data latih. Parameter terbaik yang tercatat adalah `C=2.0`, `max_features=10000`, dan `ngram_range=(1,2)`.

### Model 2 — Advanced: XGBoost + SVD + Fitur Gaya

Model ini menggabungkan 200 komponen TruncatedSVD dari TF-IDF dengan enam fitur gaya penulisan, sehingga menghasilkan 206 fitur padat. Tuning memakai `RandomizedSearchCV` 5-fold pada data latih; *early stopping* menghentikan pelatihan pada iterasi ke-327 dari batas 500 pohon.

### Model 3 — Deep Learning: Fine-tuning IndoBERT

Model menggunakan `indobenchmark/indobert-base-p1` untuk klasifikasi dua kelas. Input diproses dengan tokenizer IndoBERT menjadi `input_ids` dan `attention_mask` dengan panjang maksimum 128 token. Notebook membandingkan *learning rate* `2e-5` dan `3e-5` selama maksimum empat epoch; konfigurasi terbaik yang tercatat menggunakan `3e-5`. Jumlah parameter model adalah **124.442.882**, seluruhnya trainable.

Notebook eksperimen: [fine-tuning IndoBERT](notebooks/05_tuning_indobert_dl.ipynb).

## 4. Hasil Evaluasi Validation Set

Semua hasil pada tabel berikut menggunakan **1.951 sampel validation** pada threshold default 0,50. Angka dirangkum dari artefak metrik proyek.

| Model | Macro F1 | Precision HS | Recall HS | F1 HS | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression + TF-IDF (tuned) | 0,8428 | 0,8119 | 0,8277 | 0,8197 | 0,9207 | 0,8842 |
| XGBoost + SVD-200 + fitur gaya (tuned) | 0,8324 | 0,8229 | 0,7840 | 0,8030 | 0,9106 | 0,8900 |
| **IndoBERT (tuned)** | **0,8788** | 0,8442 | **0,8811** | **0,8622** | **0,9443** | **0,9250** |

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
