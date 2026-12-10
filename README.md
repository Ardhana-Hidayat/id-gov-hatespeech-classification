# LAPORAN PROYEK MACHINE LEARNING

## Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning

---

## INFORMASI PROYEK

**Judul Proyek:**  
Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning

**Nama Mahasiswa:**  
1. Ardhana Syah Hidayat (244311037)  
2. Muhammad Adam Al-Kidri (244311050)

**NIM:** 244311037 / 244311050  
**Program Studi:** Teknologi Informasi  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddin, S.Kom., M.Kom.  
**Tahun Akademik:** 2026/2027 — Semester Ganjil  
**Link GitHub Repository:** https://github.com/Ardhana-Hidayat/id-gov-hatespeech-classification  
**Link Demo Aplikasi (Streamlit):** https://id-gov-hatespeech.streamlit.app/  
**Link Video Pembahasan:** https://drive.google.com/file/d/1hVjt_3ckr8lgOz6RoLmOuP38PM8F5Q-m/view    
**SDG yang Dipilih:** SDG 16 — Perdamaian, Keadilan, dan Kelembagaan yang Tangguh (*Peace, Justice and Strong Institutions*)  
**Target SDG yang Relevan:** Target 16.10 — menjamin akses publik terhadap informasi dan melindungi kebebasan mendasar; Target 16.7 — memastikan pengambilan keputusan yang responsif, inklusif, partisipatif, dan representatif.

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang iteratif. Setiap bagian diberi label **\[L\]**, **\[M\]**, **\[O\]**, atau **\[P\]** agar keterkaitan antar tahap mudah dilacak.

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
| :---- | :---- | :---- | :---- |
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6.1.1–6.1.3, 6.2.1–6.2.3, 6.3.1–6.3.3 |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6.1.4, 6.2.4–6.2.5, 6.3.4–6.3.6 |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```text
L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
       ▲                                                                   │
       └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

Proyek ini melewati satu siklus L → M → O → P dan melakukan iterasi berdasarkan validation set: memperbaiki representasi fitur XGBoost (SVD 100 → 200), menambahkan pembobotan kelas dan *warmup* pada IndoBERT, serta menetapkan kebijakan *decision threshold* untuk melindungi kritik warga yang sah. Test set telah digunakan untuk evaluasi historis model IndoBERT 4 epoch, lalu dipakai sekali lagi untuk evaluasi deskriptif checkpoint final run ulang 10 epoch setelah seluruh keputusan training dan threshold dibekukan pada validation. Karena test yang sama telah pernah diperiksa, hasil run ulang bukan estimasi holdout yang sepenuhnya independen; hasil test historis 4 epoch tetap tidak boleh dianggap sebagai hasil checkpoint final run ulang tanpa caveat tersebut.

---

## 1. LEARNING OUTCOMES

| Learning Outcome | Bukti Pemenuhan |
| :---- | :---- |
| **\[L\]** Mengidentifikasi masalah nyata dari ide sendiri yang selaras dengan SDGs | Masalah moderasi konten pada diskursus pemerintahan Indonesia dirumuskan pada Bab 2–3 dan dikaitkan dengan SDG 16 Target 16.10 & 16.7. |
| **\[L\]** Melakukan EDA komprehensif | Empat visualisasi EDA beserta insight pada Bab 4.4; notebook `01_learning_problem_eda.ipynb`. |
| **\[L\]** Melakukan data preparation sesuai karakteristik dataset | Cleaning, normalisasi slang, dua varian teks, enam fitur gaya penulisan, split 70/15/15, dan bukti bebas leakage pada Bab 5. |
| **\[M\]** Merancang tiga model dengan justifikasi hypothesis space dan inductive bias | Logistic Regression (baseline), XGBoost (advanced), dan IndoBERT (deep learning) pada Bab 6.1–6.3. |
| **\[O\]** Mengoptimasi model secara sistematis | Grid Search, Randomized Search, early stopping, class weighting, warmup, gradient clipping, dan threshold tuning pada Bab 6. Dua kandidat IndoBERT masing-masing dilatih 10 epoch dan dibandingkan berdasarkan validation Macro F1. |
| **\[P\]** Menggunakan metrik evaluasi yang relevan dan menganalisis hasil | Accuracy, Macro F1, Precision/Recall/F1 kelas HS, ROC-AUC, PR-AUC, confusion matrix, error analysis, dan perbandingan tiga model pada Bab 7. |
| Melaporkan hasil eksperimen secara ilmiah dan sistematis | Laporan ini, artefak JSON/CSV di `results/`, dan gambar di `docs/figures/`. |
| Mengunggah seluruh kode proyek ke GitHub | Repository publik pada tautan di atas; struktur folder di Bab 10.1. |
| Menerapkan prinsip software engineering | Pipeline modular, random seed 42, artefak split tervalidasi, `requirements.txt`, `.gitignore`, dan notebook eksperimen terpisah. |

---

## 2. PROJECT OVERVIEW **\[L\]**

### 2.1 Latar Belakang

Media sosial telah menjadi ruang publik utama bagi masyarakat Indonesia untuk memperoleh informasi, berdiskusi, dan menyampaikan tanggapan terhadap kebijakan pemerintah. Namun, volume interaksi yang tinggi juga membawa ujaran kebencian (*hate speech*) dan bahasa kasar (*abusive language*) yang menyerang individu, kelompok, maupun institusi secara tidak proporsional. Ibrohim dan Budi (2019) menunjukkan bahwa ujaran kebencian di Twitter Indonesia memiliki target, kategori, dan tingkat keparahan yang beragam, sehingga deteksi otomatis tidak cukup hanya mengenali kata kasar, tetapi perlu memahami konteks dan target serangan.

Moderasi manual tidak mampu mengimbangi kecepatan produksi konten dan rentan terhadap subjektivitas moderator. Sebaliknya, pemfilteran berbasis kata kunci gagal memahami singkatan, bahasa gaul, sarkasme, dan negasi yang umum dalam bahasa Indonesia media sosial. Akibatnya, sistem yang terlalu agresif berisiko menyensor kritik kebijakan yang sah, sedangkan sistem yang terlalu longgar membiarkan ujaran kebencian menyebar. Proyek ini membandingkan tiga pendekatan—model linear, model ansambel pohon, dan Transformer pra-latih—untuk memisahkan ujaran kebencian destruktif dari kritik atau opini publik yang sah.

Manfaat proyek ini bersifat ganda. Bagi instansi publik, sistem dapat menjadi penyaring awal (*public listening filter*) untuk menyerap aspirasi warga tanpa tenggelam oleh konten destruktif. Bagi penelitian, proyek menyediakan perbandingan empiris antara TF-IDF, XGBoost dengan fitur gaya penulisan, dan IndoBERT pada dataset bahasa Indonesia yang sama, dengan protokol pencegahan kebocoran data yang ketat. Bagi masyarakat, sistem yang diaudit *false positive*-nya dapat membantu menjaga kebebasan berpendapat sekaligus mengurangi intimidasi siber.

Secara metodologis, proyek ini mengikuti praktik *supervised binary text classification*. Representasi TF-IDF digunakan sebagai baseline yang interpretable; XGBoost diuji untuk menangkap interaksi non-linear antara fitur leksikal dan gaya penulisan; IndoBERT (Wilie et al., 2020) digunakan karena representasi kontekstual dua arahnya mampu menangani negasi dan sarkasme yang sulit ditangkap oleh *bag-of-words*. Evaluasi tidak hanya menggunakan accuracy, tetapi juga Macro F1, Precision/Recall kelas HS, ROC-AUC, dan PR-AUC, karena akurasi saja menyesatkan pada data yang tidak seimbang.

### 2.2 Keterkaitan dengan SDGs (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban |
| :---- | :---- | :---- |
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | **SDG 16 — Perdamaian, Keadilan, dan Kelembagaan yang Tangguh**. |
| **Target SDG** | Target mana yang paling relevan? | **Target 16.10** (akses publik terhadap informasi dan perlindungan kebebasan mendasar) dan **Target 16.7** (pengambilan keputusan yang responsif, inklusif, partisipatif, dan representatif). |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | Diskursus kebijakan pemerintah di media sosial terkontaminasi ujaran kebencian dan bahasa kasar. Warga yang menyampaikan kritik sah berisiko disalahpahami atau disensor, sementara pembuat kebijakan sulit menyerap aspirasi karena sinyal penting tenggelam. Yang terdampak adalah warga, kelompok minoritas, administrator kanal publik, dan pembuat kebijakan. |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | ML cocok karena pola ujaran kebencian tidak dapat dirumuskan sebagai aturan kata kunci tunggal; model belajar dari kombinasi kata, negasi, gaya penulisan, dan konteks. Keputusan yang dibantu adalah triase konten: memprioritaskan konten untuk ditinjau manusia, bukan menghapus otomatis. |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG? | (1) Macro F1 dan ROC-AUC yang melampaui baseline menunjukkan kualitas pemisahan; (2) Precision kelas HS ≥ 0.85 pada model terbaik menunjukkan perlindungan terhadap kritik sah; (3) audit subgrup `is_gov` pada test set tidak menemukan penurunan precision pada topik pemerintahan; (4) sistem menyediakan *human-in-the-loop* filter, bukan sensor otomatis. |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | **False positive** dapat menyensor kritik sah; **false negative** membiarkan ujaran kebencian lolos. Data telah dianonimkan (`USER`, `URL`), tetapi label tunggal dari pembuat dataset dapat mengandung subjektivitas. Model juga berisiko mempelajari asosiasi topik agama/politik sebagai kebencian. Mitigasi: Macro F1, precision kelas HS, threshold tuning, audit subgrup, dan analisis kualitatif FP/FN. |

**Sumber ide:** Pengalaman mengamati kolom komentar kanal informasi pemerintah di media sosial, serta kekhawatiran bahwa moderasi berbasis kata kunci sering salah menangkap kritik warga. Ide diperkuat oleh penelitian Ibrohim dan Budi (2019) tentang deteksi ujaran kebencian multlabel di Twitter Indonesia.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek dimulai dari perumusan masalah moderasi konten pemerintah dan pemilihan dataset Twitter Indonesia yang relevan dengan SDG 16 (**L**). Data dipahami melalui EDA, dibersihkan, dinormalisasi, dan dibagi secara stratified menjadi train/validation/test dengan protokol anti-leakage (**L**). Tiga model dirancang dengan justifikasi hypothesis space dan inductive bias masing-masing (**M**), lalu dioptimasi melalui Grid Search, Randomized Search, early stopping, pembobotan kelas, warmup, dan threshold tuning (**O**). Test set digunakan untuk evaluasi historis 4 epoch, dilengkapi confusion matrix, error analysis, dan perbandingan tiga model (**P**). Fine-tuning 10 epoch (run awal) hanya menggunakan validation; checkpoint final run ulang 10 epoch kemudian dievaluasi satu kali secara deskriptif pada test yang sama setelah checkpoint dan threshold validation dikunci. Hasil tersebut dilaporkan terpisah di Bab 7.2.3.1 dengan caveat bahwa test telah digunakan sebelumnya. Temuan evaluasi historis—terutama information bottleneck pada SVD dan precision kelas HS yang pada tahap awal belum mencapai target—memicu iterasi perbaikan pada tahap **M** dan **O**, yang didokumentasikan pada Bab 7.5.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING **\[L\]**

### 3.1 Problem Statements

1. **Kualitas representasi teks:** Bagaimana merancang prapemrosesan dan ekstraksi fitur yang mampu merepresentasikan bahasa Indonesia tidak baku—singkatan, slang, sarkasme, dan negasi—tanpa membuang sinyal yang membedakan kritik sah dari ujaran kebencian?
2. **Perbandingan arsitektur:** Seberapa besar perbedaan performa Logistic Regression + TF-IDF, XGBoost + SVD + fitur gaya penulisan, dan fine-tuning IndoBERT dalam mengklasifikasikan ujaran kebencian pada test set yang sama?
3. **Perlindungan kritik sah:** Bagaimana menekan *false positive* pada kelas Non-HS agar kritik kebijakan pemerintah tidak salah dilabeli sebagai ujaran kebencian, tanpa mengorbankan kemampuan menangkap ujaran kebencian yang sebenarnya?
4. **Generalisasi dan audit:** Apakah model terbaik tetap stabil pada test set, dan jenis kesalahan linguistik apa yang masih dominan sehingga dapat dijadikan dasar perbaikan?

### 3.2 Formulasi Learning Problem (WAJIB)

| Komponen | Pertanyaan Panduan | Jawaban |
| :---- | :---- | :---- |
| **Target** | Apa yang diprediksi? Jenis tugas? | Memprediksi label biner `HS` untuk setiap cuitan: `1` = ujaran kebencian, `0` = bukan ujaran kebencian (informasi netral, opini, atau kritik sah). Tugas: **supervised binary text classification** (NLP). |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis? Metrik keberhasilan utama? | Meminimalkan **binary cross-entropy (log-loss)** selama pelatihan, dengan regularisasi L2 untuk model linear dan penalti kompleksitas pohon untuk XGBoost. Metrik utama: **Macro F1 ≥ 0.85**, **ROC-AUC ≥ 0.88**, dan **Precision kelas HS ≥ 0.85** pada operating point yang dipilih. |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data | Dataset publik *Indonesian Abusive and Hate Speech Twitter Text* (Ibrohim & Budi, 2019), 13.169 baris mentah; setelah cleaning 13.008 baris; 9.105 train / 1.951 validation / 1.952 test. Data teks berbahasa Indonesia tidak baku. Asumsi: sampel mendekati i.i.d. setelah split stratified; tidak ada teks identik lintas split; statistik TF-IDF/scaler hanya di-fit pada train. |

Secara formal, untuk setiap cuitan dengan representasi fitur $\mathbf{x}_i$ dan label $y_i \in \{0,1\}$, model mempelajari fungsi $f_\theta: \mathcal{X} \to [0,1]$ yang mengestimasi $P(Y=1 \mid \mathbf{x}_i)$. Parameter $\theta$ dipilih dengan meminimalkan:

$$
\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i \log \hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right] + \lambda \Omega(\theta),
$$

dengan $\Omega(\theta)$ adalah penalti kompleksitas (L2 untuk Logistic Regression, penalti pohon untuk XGBoost) dan $\lambda$ adalah kekuatan regularisasi.

### 3.3 Goals

1. Membangun pipeline prapemrosesan teks Indonesia dan tiga model klasifikasi biner yang **bebas data leakage**, dapat dijalankan ulang dengan `random_state=42`.
2. Mencapai **Macro F1 ≥ 0.85** dan **ROC-AUC ≥ 0.88** pada test set dengan model terbaik.
3. Mencapai **Precision kelas HS ≥ 0.85** pada operating point yang dipilih, sebagai bentuk perlindungan terhadap kritik warga yang sah (SDG 16 Target 16.10).
4. Membandingkan tiga model secara adil pada test set yang sama, mencakup metrik performa, waktu training, waktu inference, confusion matrix, dan error analysis.
5. Menyediakan prototipe penyaring *human-in-the-loop* yang dapat diaudit, sebagai kontribusi tidak langsung terhadap Target 16.7 dan 16.10.

### 3.4 Solution Approach **\[M\]**

#### Model 1 — Baseline Model

**Pilihan:** Logistic Regression dengan representasi TF-IDF unigram–bigram.

**Alasan:** Model linear ini cepat, stabil pada ruang fitur sparse berdimensi tinggi, dan koefisiennya dapat dibaca langsung sebagai bobot kata. Ia memberikan *benchmark* yang kuat sebelum model yang lebih kompleks diuji. Regularisasi L2 mencegah overfitting pada kata-kata langka, sedangkan `class_weight='balanced'` menangani ketimpangan kelas ringan (1.37 : 1).

#### Model 2 — Advanced / ML Model

**Pilihan:** XGBoost Classifier dengan fitur gabungan TruncatedSVD dari TF-IDF dan enam fitur gaya penulisan.

**Alasan:** XGBoost membangun ansambel pohon secara sekuensial dan mampu menangkap interaksi non-linear yang tidak dapat direpresentasikan model aditif linear. Fitur gaya penulisan—panjang teks, rasio huruf kapital, jumlah tanda seru/tanya, jumlah mention, dan kepadatan kata kasar—memberi sinyal meta-linguistik yang hilang dari *bag-of-words*. SVD mempercepat pencarian split dan meredam noise leksikal.

#### Model 3 — Deep Learning Model (WAJIB)

**Pilihan:** Fine-tuning **IndoBERT** (`indobenchmark/indobert-base-p1`), sebuah Transformer berbasis BERT untuk bahasa Indonesia.

**Alasan:** Makna kata dalam bahasa Indonesia media sosial sangat bergantung pada konteks. Kata yang sama dapat menjadi kritik sah atau serangan kebencian tergantung negasi, sarkasme, dan target kalimat. Mekanisme *self-attention* dua arah IndoBERT memungkinkan model mempertimbangkan seluruh konteks, bukan hanya frekuensi kata. Model ini juga telah dipralatih pada korpus bahasa Indonesia yang besar (Wilie et al., 2020), sehingga lebih efisien dilatih pada dataset berukuran sedang.

**Status terhadap persyaratan modul Optimization:**

- ✅ Dua konfigurasi historis telah dibandingkan: baseline 2 epoch dan tuned 4 epoch. Notebook tuning sebelumnya juga membandingkan learning rate.
- ✅ Hasil eksperimen 4 epoch terdahulu memiliki plot training/validation loss dan metrik validation per epoch.
- ✅ Waktu/resource dan evaluasi test tercatat untuk model dari run 4 epoch terdahulu.
- ✅ Dua kandidat learning rate (`2e-5` dan `3e-5`) telah dijalankan masing-masing selama 10 epoch dan metrik epoch tersedia pada log Colab.
- ✅ JSON run awal mencatat riwayat, checkpoint terbaik, dan waktu training untuk kedua kandidat (`2e-5`: 841,67 detik; `3e-5`: 837,10 detik).
- ✅ Bobot checkpoint final tersedia di `models/indobert.pt`; file ini berasal dari **run ulang** konfigurasi terpilih `lr=2e-5` (best epoch 8), bukan checkpoint run awal yang tidak ditemukan. Provenance dan hash dicatat di `results/dl_indobert_10epoch_retrain_val_metrics.json`.
- ✅ Plot loss dan metrik aktual kedua kandidat run awal 10 epoch tersedia di `docs/figures/fig10_indobert_10epoch_loss.png` dan `docs/figures/fig11_indobert_10epoch_metrics.png`. Plot run ulang final tersedia di `docs/figures/fig12_indobert_10epoch_retrain_loss.png` dan `docs/figures/fig13_indobert_10epoch_retrain_metrics.png`.
- ✅ Threshold final sudah dihitung dari validation saja menggunakan checkpoint run ulang: threshold `0,00184268`, Precision HS `0,8509`, Recall HS `0,8519`, Macro F1 `0,8713`; `target_met: true`, `test_set_used: false`. Artefak: `results/indobert_10epoch_threshold_validation.json`.
- ✅ Evaluasi test deskriptif checkpoint final run ulang selesai dijalankan satu kali pada 6 Desember 2026 memakai `src/evaluate_indobert_final_test.py`: 1.952 sampel, `device: cuda`, hash checkpoint `3f5fad44...047fc0`, waktu inferensi 17,71 detik. Hasil tersimpan di `results/indobert_10epoch_retrain_test_metrics.json` dan dilaporkan terpisah di Bab 7.2.3.1.
- ⏳ Asistensi Checkpoint 3 belum dikonfirmasi terlaksana; bahan diskusi dan hasil test aktual tersedia pada `docs/archive/checkpoint-3-indobert-assistance.md`.

> Catatan status: metrik test di bagian utama Bab 7.2.3 dan tabel perbandingan Bab 7.3 tetap berasal dari model run historis 4 epoch. Checkpoint final run ulang 10 epoch memiliki evaluasi test deskriptif tersendiri di Bab 7.2.3.1; angka tersebut tidak boleh digabungkan ke tabel perbandingan seolah-olah merupakan eksperimen holdout independen, karena test yang sama telah dipakai untuk run historis 4 epoch. Checkpoint run awal 10 epoch tidak tersedia, sehingga run ulang dipakai untuk evaluasi threshold final. Asistensi Checkpoint 3 masih menunggu penyelesaian.

---

## 4. DATA UNDERSTANDING **\[L\]**

### 4.1 Informasi Dataset

**Sumber Dataset:** Kaggle — *Indonesian Abusive and Hate Speech Twitter Text* oleh Ibrohim dan Budi (2019), `https://www.kaggle.com/datasets/ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text`.

**Deskripsi Dataset:**

- Jumlah baris (mentah): **13.169**
- Jumlah kolom (mentah): **13** (1 teks, 1 target, 11 kolom konteks)
- Tipe data: **Text / NLP**
- Ukuran file utama: **1.77 MB** (`data.csv`, encoding `latin1`)
- Format file: **CSV**
- File pendukung: `new_kamusalay.csv` (15.167 pasangan kata tidak baku → baku, 0.27 MB) dan `abusive.csv` (125 kata kasar, < 0.01 MB)
- Distribusi target mentah: **7.608 Non-HS (57.77%)** dan **5.561 HS (42.23%)**
- Setelah cleaning: **13.008 baris** (9.105 train / 1.951 validation / 1.952 test)

### 4.2 Deskripsi Fitur

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
| :---- | :---- | :---- | :---- |
| `Tweet` | String | Teks cuitan mentah; `USER` dan `URL` sudah dianonimkan | `"USER dasar tolol..."` |
| `HS` | Binary | Target: 1 = hate speech, 0 = non-hate speech | 0, 1 |
| `Abusive` | Binary | 1 = mengandung bahasa kasar | 0, 1 |
| `HS_Individual` | Binary | Kebencian menyasar individu | 0, 1 |
| `HS_Group` | Binary | Kebencian menyasar kelompok | 0, 1 |
| `HS_Religion` | Binary | Kebencian berbasis agama | 0, 1 |
| `HS_Race` | Binary | Kebencian berbasis ras/etnis | 0, 1 |
| `HS_Physical` | Binary | Kebencian menyasar fisik/disabilitas | 0, 1 |
| `HS_Gender` | Binary | Kebencian berbasis gender/orientasi seksual | 0, 1 |
| `HS_Other` | Binary | Kebencian lain (hinaan/sindiran) | 0, 1 |
| `HS_Weak` | Binary | Intensitas lemah | 0, 1 |
| `HS_Moderate` | Binary | Intensitas sedang | 0, 1 |
| `HS_Strong` | Binary | Intensitas kuat | 0, 1 |
| `text_clean_contextual` | String | Teks bersih + normalisasi kamus; stopword dipertahankan; untuk IndoBERT | `"tidak setuju dengan kebijakan..."` |
| `text_clean_lexical` | String | Teks bersih; stopword umum dibuang kecuali kata negasi; untuk TF-IDF | `"setuju kebijakan..."` |
| `char_length` | Integer | Jumlah karakter teks mentah | 256 |
| `word_count` | Integer | Jumlah kata | 39 |
| `caps_ratio` | Float | Rasio huruf kapital terhadap panjang teks | 0.0233 |
| `exclamation_count` | Integer | Jumlah `!` dan `?` | 1 |
| `user_mention_count` | Integer | Jumlah token `USER` | 0 |
| `abusive_lexicon_count` | Integer | Jumlah token yang cocok dengan `abusive.csv` | 0 |
| `is_gov` | Binary | 1 = memuat kata kunci pemerintahan/politik; **hanya audit subgrup, bukan fitur** | 0, 1 |

> **Peringatan target leakage.** Kolom `Abusive` dan seluruh `HS_*` diturunkan dari anotasi yang sama dengan `HS`. Memasukkannya sebagai fitur $X$ berarti model menerima “kunci jawaban” dan akan menghasilkan skor uji yang palsu. Kolom-kolom tersebut hanya digunakan untuk EDA dan *error analysis*. Fitur `is_gov` juga tidak dimasukkan ke $X$ agar model tidak belajar bahwa “topik pemerintahan = kebencian”.

### 4.3 Kondisi Data

| Aspek | Temuan | Penanganan |
| :---- | :---- | :---- |
| **Missing values** | 0 sel kosong pada 13 kolom mentah | Tidak perlu imputasi. |
| **Duplicate data** | 146 baris duplikat teks identik | Dihapus sebelum split agar teks yang sama tidak muncul di train dan test. |
| **Label bertentangan** | 8 tweet (28 baris) memiliki teks identik tetapi label `HS` berbeda | Seluruh baris dibuang karena label tidak reliabel. |
| **Outliers** | 24 baris (0.18%) panjang teks di atas batas IQR (292 karakter; maksimum 561) | Tidak dihapus karena teks panjang sering memuat narasi kebencian; ditangani dengan scaling dan `max_length=128`. |
| **Imbalanced data** | 42.23% HS vs 57.77% Non-HS (rasio 1.37 : 1) | Imbalance ringan; digunakan `class_weight='balanced'` dan metrik Macro F1, bukan resampling. |
| **Noise** | Token `USER`, `URL`, `RT`, kode hex `\xNN`, emoji, dan tanda baca | Dibersihkan dengan regex; `!` dan `?` tetap dihitung sebagai fitur. |
| **Data quality issues** | Teks tidak baku, singkatan, campur bahasa daerah/asing, dan sarkasme | Dinormalisasi dengan kamus 15.167 entri; sarkasme ditangani oleh model kontekstual. |
| **Asumsi data** | Sampel dianggap mendekati i.i.d. setelah split stratified; tidak ada teks identik lintas split; statistik transformasi hanya dari train | Diverifikasi dengan `assert` pada notebook 02 dan `split_manifest.json` (SHA-256 teks test). |

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Distribusi Kelas Target dan Proporsi HS pada Topik Pemerintahan

![Distribusi kelas dan topik pemerintahan](docs/figures/fig01_eda_distribusi_dan_topik.png)

**Insight:** Dari 13.008 data bersih, terdapat **7.511 Non-HS (57.7%)** dan **5.497 HS (42.3%)**. Baseline “selalu tebak kelas mayoritas” sudah mencapai akurasi 57.7%, sehingga accuracy saja tidak cukup; evaluasi harus menggunakan Macro F1 dan Precision/Recall kelas HS. Sebanyak **4.147 cuitan (31.9%)** memuat kata kunci pemerintahan/politik, dengan proporsi HS **57.7%**—jauh lebih tinggi daripada cuitan non-pemerintahan (**35.1%**). Ini menunjukkan bahwa wacana pemerintahan memang lebih “panas”, tetapi juga menandakan risiko model menganggap semua topik politik sebagai kebencian. Karena itu `is_gov` hanya dipakai untuk audit subgrup, bukan fitur model. Risiko ini diuji pada Bab 7.4; audit test set tidak menemukan penurunan precision pada `is_gov`.

#### Visualisasi 2: Perbandingan Fitur Gaya Penulisan per Kelas

![Perbandingan fitur gaya penulisan per kelas](docs/figures/fig02_eda_gaya_penulisan.png)

**Insight:** Cuitan HS memiliki median `char_length` lebih pendek (94 vs 107.5 karakter) dan `caps_ratio` lebih tinggi (0.104 vs 0.073), sesuai dugaan bahwa ujaran kebencian sering berupa ejekan singkat dan bertempo emosional. Namun sebaran kedua kelas sangat tumpang tindih dan banyak nilai ekstrem, sehingga fitur gaya penulisan bukan penentu tunggal; ia harus digabung dengan fitur leksikal. `abusive_lexicon_count` juga tidak memisahkan kelas secara sempurna—banyak cuitan HS tidak memuat kata kasar eksplisit.

#### Visualisasi 3: Kata Dominan per Kelas

![Kata dominan per kelas](docs/figures/fig06_eda_kata_dominan.png)

**Insight:** Kata yang dominan pada kelas HS banyak berasal dari kosakata polarisasi identitas dan politik: `jokowi`, `cebong`, `komunis`, `partai`, `cina`, `ahok`, `ganti`. Kelas Non-HS juga memuat kata politik (`presiden`, `jokowi`, `gubernur`), tetapi lebih banyak disertai kata diskusi seperti `indonesia`, `daerah`, `kristen`, dan `kepala`. Ini menegaskan bahwa konteks dan pasangan kata (bigram) lebih penting daripada kehadiran kata tunggal. Hanya **11.4%** token kelas HS yang berasal dari `abusive.csv` (Non-HS: 6.2%), sehingga deteksi tidak boleh bergantung pada daftar kata kasar saja.

#### Visualisasi 4: Distribusi Panjang Teks per Kelas

![Distribusi panjang teks per kelas](docs/figures/fig06b_eda_panjang_teks.png)

**Insight:** Distribusi panjang teks kedua kelas saling tumpang tindih dengan ekor kanan panjang. Cuitan HS cenderung lebih pendek, tetapi ada pula cuitan HS panjang berbentuk narasi. Karena itu penghapusan outlier panjang justru berisiko membuang sinyal; penanganan yang lebih tepat adalah pembatasan `max_length=128` pada tokenizer dan standardisasi fitur numerik.

---

## 5. DATA PREPARATION **\[L\]**

### 5.1 Data Cleaning

| Langkah | Apa yang Dilakukan | Mengapa | Efek Jumlah Baris |
| :---- | :---- | :---- | ---: |
| Buang label konflik | Hapus 8 tweet (28 baris) dengan `HS` berbeda untuk teks identik | Tidak ada dasar objektif memilih salah satu label; mengajarkan noise | 13.169 → 13.141 |
| Deduplikasi | Hapus 126 duplikat teks exact yang tersisa | Teks identik di train dan test membuat skor uji palsu | 13.141 → 13.015 |
| Buang dokumen kosong | Hapus 7 cuitan yang hanya berisi emoji/simbol setelah cleaning | Dokumen tanpa sinyal hanya menambah noise | 13.015 → **13.008** |
| Mask token anonim | Ganti `USER`, `URL`, `RT` dengan penanda | Bukan sinyal linguistik; `USER` tetap dihitung sebagai fitur | — |
| Buang kode hex | Hapus pola `\xNN` | Artefak encoding emoji `latin1`, bukan kata | — |
| Buang simbol | Hapus semua karakter non-huruf | Tidak dipakai TF-IDF; `!`/`?` sudah menjadi fitur | — |
| Lowercase | Ubah semua huruf menjadi kecil | Menyatukan `Jokowi`/`jokowi` | — |
| Normalisasi slang | Ganti token tidak baku menggunakan `new_kamusalay.csv` | Ejaan tidak baku memecah sinyal yang sama | — |
| Stopword | Buang 803 stopword Sastrawi, kecuali kata negasi | Mengurangi dimensi TF-IDF tanpa membalik makna | — |

Dua varian teks dipertahankan karena kebutuhan model berbeda:

| Varian | Isi | Dipakai Oleh |
| :---- | :---- | :---- |
| `text_clean_contextual` | Bersih + normalisasi, **stopword utuh** | IndoBERT |
| `text_clean_lexical` | Seperti di atas, stopword umum dibuang kecuali **tidak, bukan, jangan, belum, tak, tiada, tanpa** | TF-IDF (Logistic Regression dan XGBoost) |

Contoh nyata:

| Tahap | Teks |
| :---- | :---- |
| Mentah | `RT USER: USER siapa yang telat ngasih tau elu? edan sarap gue bergaul ...` |
| Contextual | `siapa yang telat memberi tau kamu edan sarap gue bergaul ...` |
| Lexical | `telat tau edan sarap gue bergaul ...` |

Negasi dipertahankan karena “tidak setuju” dan “setuju” memiliki makna yang berlawanan; menghapus “tidak” akan membalik sentimen dan merusak klasifikasi.

### 5.2 Feature Engineering

Enam fitur numerik diekstrak dari **teks mentah**, sebelum cleaning:

| Fitur | Definisi | Rata-rata | Median | Maks | Alasan |
| :---- | :---- | ---: | ---: | ---: | :---- |
| `char_length` | Jumlah karakter | 114.10 | 100 | 561 | Panjang argumen vs ejekan singkat |
| `word_count` | Jumlah kata | 17.25 | 15 | 52 | Alternatif panjang yang tahan spasi berlebih |
| `caps_ratio` | Huruf kapital / (panjang + 1) | 0.128 | 0.086 | 0.882 | Indikator “berteriak”/emosi |
| `exclamation_count` | Jumlah `!` dan `?` | 0.519 | 0 | 43 | Intensitas emosional/retoris |
| `user_mention_count` | Jumlah token `USER` | 1.176 | 1 | 24 | Cuitan yang menyerang akun tertentu |
| `abusive_lexicon_count` | Jumlah token cocok `abusive.csv` | 0.677 | 1 | 15 | Sinyal leksikal kasar tanpa membocorkan label |

Dua keputusan penting:

1. **Ekstraksi sebelum cleaning**—`caps_ratio` dan `exclamation_count` hilang jika teks sudah di-lowercase atau dibersihkan. Ini alasan urutan ekstraksi diwajibkan.
2. **`abusive_lexicon_count` dihitung sebelum normalisasi kamus**—normalisasi slang dapat mengubah kata kasar menjadi kata baku, sehingga fitur akan *undercount* bila dihitung setelah kamus diterapkan.

Fitur `is_gov` (4.147 baris; 31.88%) dibuat untuk audit subgrup, bukan untuk model. Profilnya: cuitan pemerintahan lebih panjang (131.3 vs 106.0 karakter), tanda seru lebih banyak (0.66 vs 0.45), tetapi kata kasar lebih sedikit (0.47 vs 0.77). Artinya, kebencian di ranah pemerintahan lebih sering berbentuk serangan/sindiran berbasis argumen—kasus yang sulit bagi model leksikal dan menjadi alasan kuat memakai IndoBERT.

### 5.3 Data Transformation

| Data | Transformasi | Konfigurasi | Model |
| :---- | :---- | :---- | :---- |
| Teks *lexical* | TF-IDF unigram–bigram | `max_features=10000` (tuned), `min_df=2`, `sublinear_tf=True`, fit di train | Logistic Regression |
| Teks *lexical* | TF-IDF → TruncatedSVD | `max_features=5000`, 200 komponen, fit di train | XGBoost |
| Numerik | StandardScaler | Fit di train, transform val/test | XGBoost |
| Teks *contextual* | Tokenizer IndoBERT | `max_length=128`, `padding='max_length'`, `truncation=True` | IndoBERT |

Seluruh transformasi statistik hanya di-`fit()` pada training set. Bukti bebas leakage dijalankan sebagai `assert` di notebook 02:

- `scaler.mean_` identik dengan rata-rata train, bukan rata-rata seluruh data;
- hasil transform train berpusat di 0;
- tidak ada teks yang muncul di lebih dari satu split;
- jumlah baris ketiga split sama dengan total data bersih.

Perbandingan mean fitur train vs seluruh data (contoh):

| Fitur | Mean train (benar) | Mean seluruh data (salah) |
| :---- | ---: | ---: |
| `char_length` | 113.8134 | 114.0969 |
| `word_count` | 17.1979 | 17.2538 |
| `caps_ratio` | 0.1291 | 0.1284 |
| `exclamation_count` | 0.5094 | 0.5188 |

Selisihnya kecil pada dataset ini, tetapi prinsipnya mutlak: statistik test tidak boleh masuk ke proses latih, sekecil apa pun, karena estimasi performa menjadi terlalu optimistis.

### 5.4 Data Splitting

Strategi pembagian dua tahap: 70% train vs 30% sementara, lalu 30% dibagi dua sama besar. `stratify=y` menjaga proporsi kelas dan `random_state=42` menjamin reproduksibilitas.

| Split | Baris | Persentase | `HS=1` | Proporsi `HS=1` |
| :---- | ---: | ---: | ---: | ---: |
| Train | 9.105 | 70.0% | 3.848 | 42.26% |
| Validation | 1.951 | 15.0% | 824 | 42.23% |
| Test | 1.952 | 15.0% | 825 | 42.26% |
| **Total** | **13.008** | **100%** | **5.497** | **42.26%** |

Test set disegel sampai evaluasi akhir. `split_manifest.json` mencatat seed, jumlah baris, dan SHA-256 teks test (`def61278…9b06e`) sehingga perubahan tak sengaja dapat dideteksi. Validation set digunakan untuk hyperparameter tuning, early stopping, pemilihan checkpoint, dan pemilihan threshold. Test set dibaca untuk evaluasi historis 4 epoch di Bab 7, lalu sekali lagi untuk evaluasi deskriptif checkpoint run ulang setelah seluruh keputusan dibekukan (Bab 7.2.3.1); test tidak dipakai untuk tuning.

### 5.5 Data Balancing

**Keputusan: tidak dilakukan resampling.** Alasannya:

1. Rasio train 5.257 : 3.848 = **1.37 : 1**—imbalance ringan, bukan kasus ekstrem.
2. `class_weight='balanced'` sudah menangani ketimpangan pada fungsi kerugian tanpa mengubah distribusi data.
3. Oversampling teks menggandakan dokumen; SMOTE menciptakan vektor teks sintetis yang tidak memiliki makna linguistik. Keduanya berisiko overfitting dan evaluasi yang menyesatkan.

Bobot kelas dihitung hanya dari train: `{0: 0.866, 1: 1.183}`. Validation dan test tidak diubah jumlah maupun komposisinya.

### 5.6 Ringkasan Data Preparation

| Langkah | Apa | Mengapa | Bagaimana |
| :---- | :---- | :---- | :---- |
| Label konflik | Buang 28 baris | Label tidak reliabel | `groupby('Tweet')['HS'].nunique() > 1` |
| Deduplikasi | Buang 126 baris | Cegah leakage train–test | `drop_duplicates(subset='Tweet')` sebelum split |
| Dokumen kosong | Buang 7 baris | Tanpa sinyal teks | Filter string kosong setelah cleaning |
| Anonim & simbol | Buang `USER`/`URL`/`RT`, hex, tanda baca | Noise non-linguistik | Regex bertahap |
| Normalisasi | 15.167 entri kamus slang | Satukan variasi ejaan | Dict lookup per token |
| Stopword | 803 kata; negasi dikecualikan | Kurangi dimensi tanpa membalik makna | Sastrawi − daftar negasi |
| Fitur gaya | 6 fitur dari teks mentah | Emosi/gaya hilang saat cleaning | Regex dan rasio |
| `abusive_lexicon_count` | Hitung kata kasar pra-normalisasi | Normalisasi dapat menghapus kata kasar | Lookup `abusive.csv` |
| Fitur topik | `is_gov` hanya untuk audit | Hindari model belajar topik | Keyword matching |
| Split | 70/15/15 stratified, seed 42 | Evaluasi adil dan reproducible | `train_test_split` dua tahap |
| TF-IDF | 5.000/10.000 fitur unigram–bigram | Representasi teks | Fit train, transform val/test |
| SVD | 200 komponen | Reduksi dimensi untuk pohon | Fit train, transform val/test |
| Scaling | StandardScaler | Samakan skala fitur numerik | Fit train, transform val/test |
| Balancing | Tanpa resampling + `class_weight` | Imbalance ringan, hindari data semu | `compute_class_weight('balanced')` |
| Test set | Disegel sampai Bab 7 | Estimasi akhir tetap jujur | CSV + hash SHA-256 |

---

## 6. MODELING **\[M + O\]**

Setiap model dijelaskan dalam dua fase: **Model Design \[M\]** (sub-bagian 6.x.1–6.x.3) dan **Optimization \[O\]** (sub-bagian 6.x.4–6.x.6).

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model **\[M\]**

**Nama Model:** Logistic Regression + TF-IDF (unigram–bigram).

**Teori Singkat:** Logistic Regression adalah model klasifikasi linier probabilistik yang memetakan kombinasi linier fitur ke probabilitas kelas positif melalui fungsi sigmoid (implementasi scikit-learn: Pedregosa et al., 2011):

$$
P(Y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x}+b) = \frac{1}{1+e^{-(\mathbf{w}^T\mathbf{x}+b)}}.
$$

Parameter diestimasi dengan meminimalkan binary cross-entropy ditambah penalti L2:

$$
\mathcal{L}(\mathbf{w},b) = -\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\hat{y}_i + (1-y_i)\log(1-\hat{y}_i)\right] + \frac{1}{2C}\|\mathbf{w}\|_2^2.
$$

**Alasan Pemilihan:** Model ini memberikan *linear benchmark* yang cepat dan transparan. Pada ruang TF-IDF yang sparse dan berdimensi tinggi, model linear sering sangat kuat karena batas keputusan dapat memanfaatkan setiap token secara langsung. Koefisiennya juga memungkinkan audit kata pemicu, yang penting untuk menjelaskan mengapa sebuah cuitan diklasifikasikan sebagai kebencian.

#### 6.1.2 Hypothesis Space & Inductive Bias **\[M\]**

- **Model family / arsitektur:** Model linear probabilistik (logistik).
- **Hypothesis space:** Himpunan semua fungsi $f_{\mathbf{w},b}(\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x}+b)$ dengan $\mathbf{w}\in\mathbb{R}^D$, $b\in\mathbb{R}$. Pada threshold 0.5, batas keputusan berupa hyperplane datar berdimensi $D-1$.
- **Inductive bias / asumsi:** (1) log-odds berhubungan linier dengan fitur; (2) kontribusi token bersifat aditif dan independen; (3) prior Gaussian pada bobot melalui penalti L2.
- **Implikasi terhadap dataset:** Asumsi linearitas cocok untuk sinyal leksikal eksplisit (`tolol`, `bubarkan`, `cebong`), tetapi kurang cocok untuk sarkasme, negasi, dan interaksi antar-kata. Bigram membantu menangkap sebagian konteks lokal, tetapi tidak menangkap konteks jarak jauh.

#### 6.1.3 Implementasi (Ringkas) **\[M\]**

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

model_baseline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2), max_features=10000,
        min_df=2, sublinear_tf=True
    )),
    ("clf", LogisticRegression(
        C=2.0, class_weight="balanced",
        solver="lbfgs", max_iter=1000, random_state=42
    )),
])
model_baseline.fit(X_train, y_train)
y_pred = model_baseline.predict(X_test)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi **\[O\]**

**Objective/loss yang dioptimalkan:** Binary cross-entropy (log-loss) + penalti L2.

**Konfigurasi awal (Minggu 3):**

| Parameter | Nilai |
| :---- | :---- |
| `tfidf__ngram_range` | `(1, 2)` |
| `tfidf__max_features` | 5.000 |
| `tfidf__min_df` | 2 |
| `tfidf__sublinear_tf` | `True` |
| `clf__C` | 1.0 |
| `clf__class_weight` | `balanced` |
| `clf__solver` | `lbfgs` |
| `clf__max_iter` | 1.000 |

**Hyperparameter tuning (5-fold Stratified GridSearchCV pada train):**

- Search space: `ngram_range` ∈ {(1,1), (1,2)}; `max_features` ∈ {5.000, 10.000, 15.000}; `C` ∈ {0.5, 1.0, 2.0, 5.0}; `min_df=2`; `class_weight='balanced'`.
- Jumlah kandidat: 24 × 5 fold = **120 fits**.
- **Best CV Macro F1:** **0.8323**.
- **Best parameters:** `C=2.0`, `max_features=10000`, `ngram_range=(1,2)`.
- **Train vs validation:** Train Macro F1 = 0.9301 vs Validation Macro F1 = 0.8428 (gap 0.0873), masih wajar untuk model linear pada fitur sparse.

**Optimasi decision threshold:** Pada validation set, threshold 0.60 menaikkan Precision HS dari 0.8119 menjadi **0.8693**, dengan Recall HS turun menjadi 0.7427 dan Macro F1 0.8365. Threshold ini adalah operating point etis untuk melindungi kritik sah.

#### 6.1.5 Hasil Awal **\[O → P\]**

**Hasil validation set sebelum tuning (N = 1.951):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8462 |
| Macro F1 | 0.8414 |
| Precision HS | 0.8167 |
| Recall HS | 0.8167 |
| F1 HS | 0.8167 |
| ROC-AUC | 0.9168 |
| PR-AUC | 0.8794 |

**Confusion matrix validation (initial):**

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **976** (TN) | **151** (FP) |
| HS (1) | **151** (FN) | **673** (TP) |

**Hasil validation set sesudah tuning:**

| Metrik | Sebelum Tuning | Sesudah Tuning | Selisih |
| :---- | ---: | ---: | ---: |
| Macro F1 | 0.8414 | **0.8428** | +0.0014 |
| Precision HS | 0.8167 | 0.8119 | −0.0048 |
| Recall HS | 0.8167 | **0.8277** | +0.0110 |
| F1 HS | 0.8167 | **0.8197** | +0.0030 |
| ROC-AUC | 0.9168 | **0.9207** | +0.0039 |
| PR-AUC | 0.8794 | **0.8842** | +0.0048 |

**Analisis koefisien (model awal):** Kata dengan koefisien positif terbesar adalah `cebong` (+5.85), `prabowo` (+4.53), `ahok` (+4.23), `lengserkan` (+4.22), `bubarkan` (+4.16), `jokowi` (+4.12), `tolol` (+4.11). Unigram nama figur politik memiliki asosiasi positif karena sering muncul dalam cuitan serangan, tetapi bigram resmi `presiden jokowi` memiliki koefisien negatif (−2.76). Ini membuktikan pentingnya bigram untuk membedakan pemberitaan formal dari hujatan. Beberapa istilah identitas justru memiliki koefisien negatif (mis. `katolik` −3.24, `sipit` −2.25) karena konteks dominan di data latih adalah diskusi agama atau kutipan; temuan ini menandai keterbatasan *bag-of-words* dan perlunya audit fairness.

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model **\[M\]**

**Nama Model:** XGBoost Classifier + TruncatedSVD(200) + enam fitur gaya penulisan.

**Teori Singkat:** XGBoost (Chen & Guestrin, 2016) adalah ansambel aditif dari $K$ pohon regresi CART yang dibangun secara sekuensial. Setiap pohon baru mengoreksi residual ansambel sebelumnya. Prediksi akhir adalah jumlah skor seluruh pohon:

$$
\hat{y}_i = \sum_{k=1}^{K} f_k(\mathbf{x}_i), \qquad f_k \in \mathcal{F}.
$$

Fungsi objektifnya menggabungkan loss pelatihan dan penalti kompleksitas pohon:

$$
\mathcal{L}(\phi) = \sum_{i=1}^{N} l(y_i,\hat{y}_i) + \sum_{k=1}^{K}\Omega(f_k), \qquad \Omega(f) = \gamma T + \frac{1}{2}\lambda\|w\|^2.
$$

XGBoost menggunakan aproksimasi Taylor orde kedua untuk menentukan split dan bobot daun, sehingga mampu menangkap interaksi non-linear dan melakukan seleksi fitur otomatis.

**Alasan Pemilihan:** XGBoost diuji sebagai model advanced karena mampu menangkap interaksi seperti “cuitan pendek + huruf kapital tinggi + kata kasar” yang tidak dapat direpresentasikan model aditif linear. Fitur gaya penulisan memberi sinyal meta-linguistik yang hilang dari TF-IDF, sedangkan SVD meredam noise dan mempercepat pencarian split.

**Keunggulan:**

- Menangkap interaksi non-linear dan ambang (*threshold*) pada fitur.
- Robust terhadap skala fitur dan outlier.
- Memiliki feature importance untuk audit.
- Regularisasi bawaan (L1/L2, shrinkage, subsampling) cukup lengkap.

**Kelemahan:**

- Non-konveks, sehingga hasil dapat bervariasi terhadap hyperparameter dan seed.
- Kurang efisien pada matriks TF-IDF sparse berdimensi sangat tinggi tanpa reduksi.
- SVD memutar ruang fitur sehingga split sejajar sumbu menjadi kurang alami.
- Interpretasi feature importance tidak menunjukkan arah pengaruh.

#### 6.2.2 Hypothesis Space & Inductive Bias **\[M\]**

- **Model family / arsitektur:** Ensemble pohon keputusan gradient boosting.
- **Hypothesis space:** Keluarga fungsi aditif $f(\mathbf{x})=\sum_{k=1}^{K}f_k(\mathbf{x})$, dengan setiap pohon $f_k$ adalah partisi piecewise-constant pada ruang fitur. Dengan `max_depth=8`, satu pohon dapat merepresentasikan interaksi hingga orde 8.
- **Inductive bias / asumsi:** (1) batas keputusan dapat didekati dengan partisi sejajar sumbu (*axis-aligned*); (2) interaksi fitur bersifat hierarkis; (3) model diarahkan ke fungsi sederhana melalui shrinkage, batas kedalaman, subsampling, dan penalti L2.
- **Perbandingan dengan baseline:** Baseline hanya dapat mempelajari efek aditif token. XGBoost dapat mempelajari konjungsi dan ambang, misalnya “jika `abusive_lexicon_count` tinggi **dan** `caps_ratio` tinggi **dan** teks pendek, maka probabilitas HS naik”. Namun, SVD merotasi ruang TF-IDF sehingga split pada komponen laten tidak selalu sejajar dengan kata asli—ini menjelaskan mengapa model advanced tidak otomatis mengungguli baseline linear pada teks.

#### 6.2.3 Implementasi (Ringkas) **\[M\]**

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import numpy as np

tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                        min_df=2, sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_val_tfidf = tfidf.transform(X_val_text)

svd = TruncatedSVD(n_components=200, random_state=42)
X_train_svd = svd.fit_transform(X_train_tfidf)
X_val_svd = svd.transform(X_val_tfidf)

style_scaler = StandardScaler()
X_train_style = style_scaler.fit_transform(train_df[STYLE_FEATURES])
X_val_style = style_scaler.transform(val_df[STYLE_FEATURES])

fused_scaler = StandardScaler()
X_train_fused = fused_scaler.fit_transform(np.hstack([X_train_svd, X_train_style]))
X_val_fused = fused_scaler.transform(np.hstack([X_val_svd, X_val_style]))

model_advanced = XGBClassifier(
    n_estimators=500, max_depth=8, learning_rate=0.03,
    min_child_weight=1, subsample=0.9, colsample_bytree=0.8,
    reg_alpha=0.0, reg_lambda=2.0,
    scale_pos_weight=5257/3848,
    objective="binary:logistic", eval_metric="logloss",
    tree_method="hist", early_stopping_rounds=20,
    random_state=42, n_jobs=-1,
)
model_advanced.fit(
    X_train_fused, y_train,
    eval_set=[(X_train_fused, y_train), (X_val_fused, y_val)],
    verbose=False,
)
```

#### 6.2.4 Optimization: Hyperparameter Tuning **\[O\]**

**Eksperimen representasi fitur (validation set):**

| Skenario Representasi | Dimensi | Varians TF-IDF Terjelaskan | Macro F1 | Precision HS | Recall HS | ROC-AUC |
| :---- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVD-100 + gaya (Minggu 3) | 106 | 23.45% | 0.8222 | 0.8055 | 0.7791 | 0.9034 |
| **SVD-200 + gaya (terpilih)** | **206** | **34.12%** | **0.8234** | 0.8054 | **0.7828** | **0.9058** |
| SVD-300 + gaya | 306 | 41.61% | 0.8149 | 0.7989 | 0.7718 | 0.9012 |
| Sparse TF-IDF + gaya | 5.006 | 100% | 0.7989 | 0.7842 | 0.7427 | 0.8854 |

SVD-200 dipilih karena memberi titik optimal antara retensi varians dan risiko noise. SVD-300 justru menurunkan performa karena komponen frekuensi rendah membawa noise, sedangkan sparse TF-IDF tanpa reduksi membuat pohon mengalami fragmentasi sinyal pada 5.006 kolom yang sangat jarang.

**Hyperparameter tuning (RandomizedSearchCV, 5-fold Stratified CV pada train):**

| Hiperparameter | Search Space | Nilai Terpilih |
| :---- | :---- | :---: |
| `n_estimators` | [100, 200, 300, 500] | **500** |
| `max_depth` | [3, 4, 6, 8] | **8** |
| `learning_rate` | [0.03, 0.05, 0.1, 0.15] | **0.03** |
| `min_child_weight` | [1, 3, 5] | **1** |
| `subsample` | [0.7, 0.8, 0.9, 1.0] | **0.9** |
| `colsample_bytree` | [0.6, 0.8, 1.0] | **0.8** |
| `reg_alpha` (L1) | [0.0, 0.1, 1.0] | **0.0** |
| `reg_lambda` (L2) | [1.0, 2.0, 5.0] | **2.0** |

- Jumlah kandidat: 25 × 5 fold = **125 fits**.
- **Best CV Macro F1:** **0.8319**.
- **Best iteration (early stopping):** **327** dari 500 pohon.

**Perbandingan validation sebelum vs sesudah tuning:**

| Metrik | Sebelum Tuning | Sesudah Tuning | Selisih |
| :---- | ---: | ---: | ---: |
| Macro F1 | 0.8222 | **0.8324** | +0.0102 |
| Precision HS | 0.8055 | **0.8229** | +0.0174 |
| Recall HS | 0.7791 | **0.7840** | +0.0049 |
| F1 HS | 0.7921 | **0.8030** | +0.0109 |
| ROC-AUC | 0.9034 | **0.9106** | +0.0072 |
| PR-AUC | 0.8806 | **0.8900** | +0.0094 |

Perbaikan terbesar datang dari SVD-200 (+1.02% Macro F1), yang mengurangi *information bottleneck* dari 23.45% menjadi 34.12% varians terjelaskan.

#### 6.2.5 Kontrol Overfitting **\[O\]**

Model dilatih ulang dengan parameter terbaik menggunakan `early_stopping_rounds=20` yang memantau `logloss` pada validation set. Pelatihan berhenti pada **iterasi 327** dari 500 pohon, sehingga 173 pohon terakhir yang berpotensi menghafal noise tidak ditambahkan.

**Analisis kurva belajar:**

- Train log-loss turun mulus dari 0.672 menuju 0.085.
- Validation log-loss turun dari 0.674 dan mencapai titik terendah pada iterasi 327 (0.387), kemudian mendatar tanpa divergensi.
- Tidak ada kenaikan validation loss yang tajam, sehingga regularisasi L2 (`reg_lambda=2.0`), subsampling baris (`0.9`), dan kolom (`0.8`) efektif menahan overfitting.

**Gap generalisasi:**

| Metrik | Nilai |
| :---- | ---: |
| Train Macro F1 | 0.9978 |
| Validation Macro F1 | 0.8324 |
| Gap | 0.1654 |

Gap sebesar 0.1654 adalah karakteristik umum ansambel pohon berkapasitas tinggi pada data teks berdimensi padat. Yang penting, seluruh metrik validasi meningkat setelah tuning dan tidak ada degradasi performa pada data yang belum dilihat.

#### 6.2.6 Hasil Model **\[O → P\]**

**Metrik validation set sesudah tuning (N = 1.951):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8375 |
| Macro F1 | **0.8324** |
| Precision HS | **0.8229** |
| Recall HS | **0.7840** |
| F1 HS | **0.8030** |
| ROC-AUC | **0.9106** |
| PR-AUC | **0.8900** |

**Confusion matrix validation (tuned):**

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **988** (TN) | **139** (FP) |
| HS (1) | **178** (FN) | **646** (TP) |

**Feature importance (tuned, 206 fitur):**

| Peringkat | Fitur | Kelompok | Gain |
| :---: | :---- | :---- | ---: |
| 1 | `SVD_008` | Komponen SVD | 0.0271 |
| 2 | `SVD_018` | Komponen SVD | 0.0194 |
| 3 | `abusive_lexicon_count` | **Gaya Penulisan** | 0.0181 |
| 4 | `SVD_005` | Komponen SVD | 0.0162 |
| 5 | `user_mention_count` | **Gaya Penulisan** | 0.0147 |
| 6 | `SVD_001` | Komponen SVD | 0.0142 |
| 7 | `SVD_056` | Komponen SVD | 0.0139 |
| 8 | `char_length` | **Gaya Penulisan** | 0.0117 |
| 9 | `SVD_042` | Komponen SVD | 0.0110 |
| 10 | `SVD_017` | Komponen SVD | 0.0107 |

Porsi gain: **93.78%** dari komponen SVD dan **6.22%** dari fitur gaya penulisan. Tiga dari enam fitur gaya penulisan masuk 8 teratas, menunjukkan bahwa sinyal meta-linguistik memang kompetitif, meskipun komponen SVD tetap mendominasi.

**Threshold tuning (validation):**

| Threshold | Macro F1 | Precision HS | Recall HS |
| :---: | ---: | ---: | ---: |
| 0.50 | 0.8324 | 0.8229 | 0.7840 |
| **0.55** | 0.8294 | **0.8525** | 0.7403 |
| 0.60 | 0.8165 | 0.8794 | 0.6699 |

Threshold 0.55 dipilih sebagai operating point etis pada validation karena mencapai Precision HS ≥ 0.85. Namun, pada test set precision-nya turun menjadi 0.8259 (lihat Bab 7.2.2), sehingga target precision tidak dapat diklaim tercapai secara final.

**Error analysis ringkas (validation):**

- **False positive:** pertanyaan hukum/politik singkat yang mengandung kata pemicu (mis. `dasar`), kutipan kata kasar di dalam narasi, dan cuitan dukungan politik dengan hashtag. Model bereaksi terhadap token permukaan dan tidak memahami negasi, kutipan, atau maksud kritik.
- **False negative:** slur rasial dalam percakapan, berita tentang perundungan, hinaan berbasis gender, dan sindiran yang bergantung konteks. Kompresi SVD membuang detail leksikal yang sebenarnya penting, sedangkan pohon tidak memiliki mekanisme khusus untuk memahami *reported speech* atau sarkasme.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **\[M\]**

**Nama Model:** IndoBERT (`indobenchmark/indobert-base-p1`) dengan *sequence classification head*.

**(Centang) Jenis Deep Learning:**

- [ ] Multilayer Perceptron (MLP) — untuk tabular
- [ ] Convolutional Neural Network (CNN) — untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) — untuk sequential/text
- [ ] Transfer Learning — untuk image
- [x] **Transformer-based — untuk NLP**
- [ ] Autoencoder — untuk unsupervised
- [ ] Neural Collaborative Filtering — untuk recommender

**Alasan Pemilihan:** IndoBERT adalah model bahasa Indonesia yang dipralatih pada korpus besar dan telah terbukti kuat pada benchmark NLP Indonesia (Wilie et al., 2020). Arsitektur Transformer dengan *self-attention* dua arah (Devlin et al., 2019) memungkinkan setiap token mempertimbangkan seluruh konteks kalimat, termasuk negasi, sarkasme, dan target serangan. Ini adalah keunggulan yang tidak dimiliki TF-IDF atau SVD, yang memperlakukan teks sebagai kumpulan fitur leksikal.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **\[M\]**

**Inductive bias arsitektur:**

- **Self-attention:** setiap token dapat bergantung pada token lain tanpa jarak tetap; cocok untuk negasi dan sarkasme yang jaraknya berjauhan.
- **Positional encoding:** urutan kata bermakna; model membedakan “pemerintah menyerang warga” dan “warga menyerang pemerintah”.
- **Pre-trained Indonesian language prior:** model sudah memahami kosakata, morfologi, dan pola bahasa Indonesia sebelum fine-tuning.
- **Weight sharing:** parameter yang sama digunakan di seluruh posisi, sehingga model efisien dan dapat generalisasi ke panjang kalimat yang berbeda.

**Hypothesis space:** Keluarga fungsi yang dibentuk oleh 12 lapis Transformer encoder, masing-masing dengan 12 attention head dan hidden size 768, diikuti classifier linier 768 → 2. Total parameter **124.442.882**, seluruhnya trainable.

**Deskripsi layer:**

| Komponen | Spesifikasi |
| :---- | :---- |
| Input | `input_ids` dan `attention_mask`, shape `(batch_size, 128)` |
| Embedding | Token + position + token-type embedding, hidden 768 |
| Encoder | 12 × Transformer layer, 12 attention head, feed-forward 3072 |
| Pooler | Linear + tanh pada representasi `[CLS]` |
| Classifier head | Linear 768 → 2 (Non-HS, HS) |
| Dropout | 0.1 pada hidden dan attention |
| Total parameter | **124.442.882** |
| Trainable parameter | **124.442.882** |

#### 6.3.3 Input & Preprocessing Khusus **\[M\]**

**Input shape:** `(batch_size, 128)` untuk `input_ids` dan `attention_mask`.

**Preprocessing khusus untuk DL:**

- Teks yang digunakan adalah `text_clean_contextual`: already lowercase, normalisasi kamus slang, **tanpa penghapusan stopword** agar kata negasi seperti “tidak”, “bukan”, dan “jangan” tetap utuh.
- Tokenizer `AutoTokenizer.from_pretrained('indobenchmark/indobert-base-p1')`.
- `max_length=128`, `padding='max_length'`, `truncation=True`.
- Tidak ada augmentasi teks karena fine-tuning Transformer pada data media sosial sudah rentan mengubah makna jika dilakukan paraphrasing otomatis.
- Class weight dihitung dari train: `[0.866, 1.183]`.

#### 6.3.4 Optimization: Konfigurasi Training **\[O\]**

**Konfigurasi training (run awal 10 epoch dan run ulang final):**

| Komponen | Nilai |
| :---- | :---- |
| Optimizer | AdamW (`weight_decay=0.01`) |
| Learning rate | **2e-5** (run awal dan run ulang 10 epoch; run 4 epoch terdahulu memakai 3e-5) |
| Loss function | `CrossEntropyLoss(weight=[0.866, 1.183])` |
| Metrics | Macro F1, precision/recall HS, ROC-AUC |
| Batch size | 16 (train); validation run awal 32, run ulang 16 |
| Epochs | **10** (run awal: best epoch 2; run ulang final: best epoch 8) |
| Validation | Validation set terpisah (`val.csv`, 1.951 baris) |
| Callbacks | Best checkpoint by Macro F1; linear warmup 10%; gradient clipping `max_norm=1.0` |
| Regularisasi | Dropout 0.1, weight decay 0.01, early checkpoint selection, class weighting |
| Mixed precision | FP16 autocast + GradScaler pada GPU |

**Eksperimen optimasi (run awal dan run ulang):**

| Eksperimen | Learning Rate | Batch Size | Epoch | Regularisasi | Best Val Loss | Best Val Macro F1 |
| :---- | :---: | :---: | :---: | :---- | :---: | :---: |
| Exp-1: Baseline DL | 5e-5 | 32 | 2 | Tanpa class weight, tanpa warmup, weight decay 0.0 | tidak tercatat | 0.8645 |
| Exp-2: Tuned DL historis | 3e-5 | 16 | 4 | Class weight, warmup 10%, weight decay 0.01, grad clipping 1.0 | 0.6852 (epoch 4) | 0.8818 (epoch 4) |
| Exp-3A: Fine-tuning 10 epoch (run awal) | 2e-5 | 16 | 10 | Class weight, warmup 10%, weight decay 0.01, grad clipping 1.0 | 0.3256 (epoch 2) | 0.8764 (epoch 2) |
| Exp-3B: Fine-tuning 10 epoch (run awal) | 3e-5 | 16 | 10 | Class weight, warmup 10%, weight decay 0.01, grad clipping 1.0 | 0.3618 (epoch 2) | 0.8753 (epoch 6) |
| **Exp-3C: Run ulang final 10 epoch** | **2e-5** | **16** | **10** | **Class weight, warmup 10%, weight decay 0.01, grad clipping 1.0** | **0.3165 (epoch 2)** | **0.8736 (epoch 8)** |

Berdasarkan kriteria pemilihan checkpoint **Validation Macro F1**, run awal memilih `2e-5` epoch 2 (0.8764), sedikit lebih tinggi daripada kandidat `3e-5` yang mencapai 0.8753 pada epoch 6. Namun checkpoint run awal tidak tersedia saat finalisasi. Konfigurasi `2e-5` dijalankan ulang; checkpoint terbaik run ulang berada pada epoch 8 dengan Macro F1 0.8736 dan Precision HS 0.8835 pada threshold 0.50. Checkpoint final `models/indobert.pt` berasal dari run ulang ini. Threshold final pada validation adalah 0.00184268 dengan Precision HS 0.8509, Recall HS 0.8519, dan Macro F1 0.8713; target precision 0.85 tercapai pada validation. Kandidat `3e-5` epoch 6 (0.8610) tetap hasil run awal dan tidak dijalankan ulang. Run historis 4 epoch (`3e-5`, Macro F1 0.8818) dan eksperimen Colab awal (0.8788) tetap hasil terpisah.

**Riwayat kandidat `3e-5`** (dari `candidate_runs` pada JSON hasil; dibulatkan empat desimal):

| Epoch | Train Loss | Val Loss | Val Macro F1 | Precision HS | Recall HS | ROC-AUC |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4503 | 0.3715 | 0.8584 | 0.8911 | 0.7743 | 0.9376 |
| 2 | 0.2897 | **0.3618** | 0.8715 | 0.8580 | 0.8434 | **0.9423** |
| 3 | 0.1642 | 0.5519 | 0.8591 | 0.8991 | 0.7682 | 0.9343 |
| 4 | 0.0881 | 0.7375 | 0.8562 | 0.8015 | 0.8823 | 0.9368 |
| 5 | 0.0380 | 0.9947 | 0.8721 | 0.8810 | 0.8180 | 0.9351 |
| **6 (best Macro F1)** | **0.0179** | 0.9776 | **0.8753** | **0.8610** | 0.8495 | 0.9335 |
| 7 | 0.0102 | 1.1697 | 0.8632 | 0.8666 | 0.8119 | 0.9268 |
| 8 | 0.0047 | 1.1664 | 0.8659 | 0.8270 | 0.8701 | 0.9192 |
| 9 | 0.0049 | 1.2283 | 0.8665 | 0.8582 | 0.8301 | 0.9278 |
| 10 | 0.0028 | 1.2206 | 0.8655 | 0.8347 | 0.8580 | 0.9212 |

#### 6.3.5 Implementasi (Ringkas) **\[M + O\]**

**Framework:** PyTorch + Hugging Face Transformers. Konfigurasi label ditetapkan eksplisit (`0=Non-HS`, `1=HS`) agar konsisten dengan dua kelas proyek; classifier head baru memang diinisialisasi saat memuat checkpoint IndoBERT pralatih. Peringatan Transformers tentang `classifier.weight`/`classifier.bias` yang `MISSING` adalah informasi bahwa head tugas downstream baru dibentuk, bukan kegagalan memuat encoder.

```python
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "indobenchmark/indobert-base-p1"
LABEL2ID = {"Non-HS": 0, "HS": 1}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
model_config = AutoConfig.from_pretrained(MODEL_NAME)
model_config.id2label = ID2LABEL
model_config.label2id = LABEL2ID
assert model_config.num_labels == 2
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, config=model_config).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps,
)
scaler = torch.amp.GradScaler("cuda")

for epoch in range(10):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        with torch.amp.autocast("cuda"):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            loss = criterion(outputs.logits, batch["labels"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
```

#### 6.3.6 Training Process & Diagnosis Optimasi **\[O\]**

**Waktu training per kandidat:** `lr=2e-5` **841,67 detik (≈14,0 menit)** dan `lr=3e-5` **837,10 detik (≈14,0 menit)** pada GPU bawaan Google Colab (`cuda`, sesuai konfirmasi pengguna). Total dua sesi training run awal tersebut **1.678,77 detik (≈28,0 menit)**, belum termasuk persiapan data/model atau overhead Colab. Run ulang final `lr=2e-5` memerlukan **1.581,47 detik (≈26,4 menit)** pada RTX 3050 Laptop 6 GB lokal. Tipe GPU Colab spesifik tidak diketahui. Run terdahulu memerlukan 656,91 detik untuk 4 epoch pada RTX 3050 Laptop 6 GB dan 322,15 detik untuk 4 epoch pada Colab GPU T4.

**Artefak hasil run awal:** `results/dl_indobert_10epoch_val_metrics.json` mencatat riwayat lengkap, metrik checkpoint terbaik, dan waktu training untuk kedua kandidat. Checkpoint run awal (`lr=2e-5`, epoch 2) tidak tersedia saat finalisasi. Plot loss dan metrik kedua kandidat dari riwayat run awal tersedia di `docs/figures/fig10_indobert_10epoch_loss.png` dan `docs/figures/fig11_indobert_10epoch_metrics.png`.

**Artefak hasil run ulang final:** `results/dl_indobert_10epoch_retrain_val_metrics.json` mencatat riwayat dan metrik run ulang; checkpoint final tersimpan di `models/indobert.pt` (salinan dari `models/indobert_10epoch_retrain.pt`, SHA-256 `3f5fad44...047fc0`). Threshold validation tersimpan di `results/indobert_10epoch_threshold_validation.json`; hasil test deskriptif tersimpan di `results/indobert_10epoch_retrain_test_metrics.json`. Plot run ulang tersedia di `docs/figures/fig12_indobert_10epoch_retrain_loss.png` dan `docs/figures/fig13_indobert_10epoch_retrain_metrics.png`.

**Riwayat Training run awal 10 epoch (historis):**

| Epoch | Train Loss | Val Loss | Val Macro F1 | Precision HS | Recall HS |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4570 | 0.3364 | 0.8655 | 0.8552 | 0.8313 |
| **2 (best)** | **0.2812** | **0.3256** | **0.8764** | **0.8483** | **0.8689** |
| 3 | 0.1547 | 0.4781 | 0.8685 | 0.8635 | 0.8289 |
| 4 | 0.0753 | 0.6193 | 0.8628 | 0.8220 | 0.8689 |
| 5 | 0.0379 | 1.1172 | 0.8578 | 0.9107 | 0.7549 |
| 6 | 0.0241 | 0.9919 | 0.8645 | 0.8219 | 0.8738 |
| 7 | 0.0081 | 1.0744 | 0.8693 | 0.8476 | 0.8507 |
| 8 | 0.0047 | 1.0894 | 0.8697 | 0.8284 | 0.8786 |
| 9 | 0.0033 | 1.1795 | 0.8702 | 0.8523 | 0.8471 |
| 10 | 0.0011 | 1.1923 | 0.8710 | 0.8587 | 0.8410 |

*Grafik historis 4 epoch tetap tersedia di `docs/figures/fig09_training_history_indobert.png`; grafik tersebut bukan visualisasi run 10 epoch. Riwayat di atas bersumber dari JSON run awal 10 epoch.*

**Diagnosis run awal 10 epoch:**

- **Overfitting:** Indikasinya kuat. Train loss turun dari 0.4570 menjadi 0.0011, sedangkan validation loss minimum pada epoch 2 (0.3256) lalu meningkat hingga 1.1923 pada epoch 10.
- **Konvergensi/checkpoint:** Validation Macro F1 tertinggi adalah 0.8764 pada epoch 2; setelah itu metrik berfluktuasi dan tidak kembali mencapai puncak tersebut. Pemilihan checkpoint epoch 2 lebih tepat daripada memakai bobot epoch terakhir.
- **Target precision dan threshold (run awal):** Checkpoint run awal (`lr=2e-5`, epoch 2) memiliki Precision HS 0.8483 pada threshold 0.50, sedikit di bawah target 0.85. Kandidat `lr=3e-5` pada checkpoint Macro F1 terbaiknya (epoch 6) memiliki Precision HS 0.8610. Threshold final tidak dihitung dari checkpoint run awal karena checkpoint tersebut tidak tersedia; evaluasi threshold final menggunakan checkpoint run ulang.
- **Batas interpretasi:** Hasil test utama di Bab 7.2.3 dan perbandingan tiga model di Bab 7.3 tetap berasal dari run historis 4 epoch. Checkpoint final run ulang 10 epoch memiliki evaluasi test deskriptif satu kali di Bab 7.2.3.1, tetapi test yang sama telah dipakai run historis; hasilnya bukan holdout independen. Run awal 10 epoch tetap tidak memiliki checkpoint maupun evaluasi test.

**Run ulang final dan threshold validation:**

Karena checkpoint run awal tidak tersedia, konfigurasi `lr=2e-5` dijalankan ulang pada RTX 3050 6GB dengan seed 42 dan split yang sama. Checkpoint terbaik run ulang berada pada epoch 8 dengan Validation Macro F1 **0.8736**, Precision HS **0.8835**, Recall HS **0.8192**, ROC-AUC **0.9336**, dan PR-AUC **0.8911** pada threshold 0.50 (TN=1.038, FP=89, FN=149, TP=675). Threshold final dipilih hanya dari validation: **0.00184268** dengan Precision HS **0.8509**, Recall HS **0.8519**, Macro F1 **0.8713**, dan confusion matrix TN=1.004, FP=123, FN=122, TP=702. Target Precision HS `>= 0.85` tercapai pada validation (`target_met: true`); `test_set_used: false`. Threshold yang sangat rendah mencerminkan distribusi probabilitas dengan class weighting, bukan persentase data. Detail hasil dan trade-off ada pada Bab 6.5.6 dan 7.2.3.1.

**Evaluasi test deskriptif (6 Desember 2026):** Setelah checkpoint dan threshold validation dikunci, checkpoint run ulang dievaluasi satu kali pada 1.952 sampel test memakai `src/evaluate_indobert_final_test.py` pada `device: cuda` (RTX 3050 6GB). Waktu inferensi loop 17,71 detik; hash checkpoint `3f5fad44...047fc0` dan hash test `487f4b2e...192fd2` cocok dengan artefak. Pada threshold default 0,50: Accuracy 0,8745, Macro F1 0,8703, Precision HS 0,8737, Recall HS 0,8218, F1 HS 0,8470, ROC-AUC 0,9397, PR-AUC 0,9150 (TN=1.029, FP=98, FN=147, TP=678). Pada threshold validation 0,00184268: Accuracy 0,8760, Macro F1 0,8732, Precision HS 0,8483, Recall HS 0,8606, F1 HS 0,8544, ROC-AUC dan PR-AUC sama (TN=1.000, FP=127, FN=115, TP=710). Target Precision HS 0,85 terpenuhi pada validation (0,8509), tetapi pada test turun menjadi 0,8483 di operating point tersebut; pada threshold 0,50 precision test 0,8737 tetapi recall 0,8218. Test tidak dipakai untuk training, pemilihan checkpoint, maupun pemilihan threshold. Detail dan caveat ada di Bab 7.2.3.1.

#### 6.3.7 Model Summary

```text
Ringkasan Arsitektur: indobenchmark/indobert-base-p1
------------------------------------------------------------
BERT Embeddings       :     38,796,288 params
BERT Encoder (12x)    :     85,054,464 params
BERT Pooler           :        590,592 params
Classifier Head (2)   :          1,538 params
------------------------------------------------------------
Total Parameters      :    124,442,882
Trainable Parameters  :    124,442,882
------------------------------------------------------------
```

---

## 7. EVALUATION **\[P\]**

### 7.1 Metrik Evaluasi

Karena tugas ini adalah klasifikasi biner dengan distribusi kelas yang tidak seimbang (42.26% HS), metrik yang digunakan adalah:

| Metrik | Definisi | Alasan |
| :---- | :---- | :---- |
| **Accuracy** | (TP + TN) / total | Gambaran umum, tetapi tidak cukup karena kelas mayoritas mendominasi. |
| **Macro F1** | Rata-rata F1 kelas 0 dan 1 tanpa pembobotan | Metrik utama; memberi bobot sama pada kedua kelas sehingga performa kelas minoritas tidak tersembunyi. |
| **Precision HS** | TP / (TP + FP) | Mengukur seberapa sering prediksi HS benar; berkaitan langsung dengan risiko menyensor kritik sah. |
| **Recall HS** | TP / (TP + FN) | Mengukur seberapa banyak ujaran kebencian berhasil ditangkap. |
| **F1 HS** | Harmonic mean precision dan recall HS | Keseimbangan kedua jenis kesalahan pada kelas positif. |
| **ROC-AUC** | Area under ROC curve | Mengukur kualitas ranking probabilitas di semua threshold. |
| **PR-AUC** | Area under precision-recall curve | Lebih informatif daripada ROC-AUC pada kelas positif yang lebih sedikit. |
| **Confusion matrix** | Tabel TN, FP, FN, TP | Menunjukkan jenis kesalahan dan menjadi dasar error analysis. |

**Justifikasi:** Objective pada Bab 3.2 adalah memaksimalkan kualitas pemisahan kelas sambil melindungi kritik sah. Accuracy saja tidak cukup karena baseline “selalu tebak Non-HS” sudah mencapai 57.7%. Macro F1 memastikan kedua kelas dinilai adil; Precision HS mengukur risiko sensor berlebih; Recall HS mengukur risiko lolosnya ujaran kebencian; ROC-AUC dan PR-AUC mengukur kualitas probabilitas yang dapat dikalibrasi threshold-nya.

### 7.2 Hasil Evaluasi Model (pada Test Set)

> **Batas protokol evaluasi.** Test set (`test.csv`, N = 1.952; 1.127 Non-HS dan 825 HS) digunakan untuk evaluasi historis model IndoBERT 4 epoch. Setelah seluruh keputusan training dan threshold run ulang 10 epoch dibekukan pada validation, checkpoint final run ulang dievaluasi satu kali secara deskriptif pada test yang sama (Bab 7.2.3.1). Karena test telah pernah diperiksa, hasil run ulang tidak menjadi estimasi holdout yang sepenuhnya independen dan tidak dipakai untuk memilih checkpoint atau threshold. Metrik test 4 epoch tetap menjadi dasar perbandingan tiga model di Bab 7.3; beberapa threshold test di Bab 7.2.3 juga dihitung dari probabilitas run historis yang sama, bukan evaluasi terpisah.
>
> **Status checklist “test set hanya dievaluasi sekali”.** Item ini **tidak terpenuhi secara ketat**: test set tidak pernah dipakai untuk training atau tuning, tetapi telah dibaca dua kali untuk evaluasi (checkpoint historis 4 epoch pada 4 Desember 2026 dan checkpoint run ulang 10 epoch pada 6 Desember 2026). Hasil 10 epoch diperlakukan sebagai evaluasi deskriptif, bukan holdout independen; jangan menggunakannya untuk memilih model atau threshold baru.

#### 7.2.1 Model 1 (Baseline)

**Metrik test set (threshold 0.50):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | **0.8345** |
| Macro F1 | **0.8306** |
| Precision HS | **0.8031** |
| Recall HS | **0.8061** |
| F1 HS | **0.8046** |
| ROC-AUC | **0.9147** |
| PR-AUC | **0.8905** |

**Confusion matrix test (threshold 0.50):**

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **964** (TN) | **163** (FP) |
| HS (1) | **160** (FN) | **665** (TP) |

**Operating point alternatif (threshold 0.60, dipilih dari validation):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8284 |
| Macro F1 | 0.8194 |
| Precision HS | **0.8540** |
| Recall HS | 0.7164 |
| F1 HS | 0.7792 |

Pada threshold 0.60, Precision HS melampaui target 0.85 (0.8540), tetapi Recall HS turun menjadi 0.7164—234 ujaran kebencian lolos. Ini adalah trade-off etis yang harus diputuskan bersama pemangku kepentingan: prioritas melindungi kritik sah versus prioritas menangkap kebencian.

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik test set (threshold 0.50):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | **0.8289** |
| Macro F1 | **0.8239** |
| Precision HS | **0.8073** |
| Recall HS | **0.7818** |
| F1 HS | **0.7943** |
| ROC-AUC | **0.9095** |
| PR-AUC | **0.8936** |

**Confusion matrix test (threshold 0.50):**

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **973** (TN) | **154** (FP) |
| HS (1) | **180** (FN) | **645** (TP) |

**Operating point alternatif (threshold 0.55, dipilih dari validation):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8325 |
| Macro F1 | 0.8265 |
| Precision HS | 0.8259 |
| Recall HS | 0.7648 |
| F1 HS | 0.7942 |

Berbeda dari validation, threshold 0.55 **tidak** mencapai Precision HS ≥ 0.85 pada test set (hanya 0.8259). Ini menunjukkan bahwa operating point yang optimal di validation tidak selalu bertahan di test—fenomena yang lazim pada dataset kecil. Klaim pencapaian target precision untuk XGBoost karena itu tidak dapat dibuat.

**Feature Importance:**

![Top 12 feature importance XGBoost](docs/figures/fig05_feature_importance_xgboost.png)

Fitur `abusive_lexicon_count` (peringkat 3), `user_mention_count` (peringkat 5), dan `char_length` (peringkat 8) masuk jajaran teratas. Namun, komponen SVD tetap mendominasi gain (93.78%), sehingga interpretasi kata-level tidak sekuat baseline.

#### 7.2.3 Model 3 (Deep Learning — validation final 10 epoch dan test historis 4 epoch)

> Hasil test pada bagian ini berasal dari checkpoint historis 4 epoch (`lr=3e-5`), bukan run awal atau run ulang 10 epoch (`lr=2e-5`). Hasil validation checkpoint final run ulang 10 epoch disajikan lebih dahulu; evaluasi test deskriptif checkpoint run ulang disajikan terpisah pada Bab 7.2.3.1.

**Hasil validation final — run ulang 10 epoch (`lr=2e-5`, checkpoint epoch 8):**

| Metrik | Validation |
| :---- | ---: |
| Accuracy | 0.8780 |
| Macro F1 | 0.8736 |
| Precision HS | 0.8835 |
| Recall HS | 0.8192 |
| F1 HS | 0.8501 |
| ROC-AUC | 0.9336 |
| PR-AUC | 0.8911 |

Confusion matrix validation pada threshold 0.50 adalah TN=1.038, FP=89, FN=149, TP=675. Hasil lengkap dan riwayat run ulang tersedia di `results/dl_indobert_10epoch_retrain_val_metrics.json`.

**Threshold final (validation only):** Dengan aturan recall HS tertinggi dan Precision HS minimal 0.85, threshold **0.00184268** terpilih. Pada threshold ini: Precision HS **0.8509**, Recall HS **0.8519**, Macro F1 **0.8713**, dan confusion matrix TN=1.004, FP=123, FN=122, TP=702. Target precision tercapai pada validation (`target_met: true`); test set tidak digunakan (`test_set_used: false`). Artefak: `results/indobert_10epoch_threshold_validation.json`. Threshold yang sangat rendah mencerminkan distribusi probabilitas dengan class weighting, bukan persentase data.

Bagian test di bawah serta tabel validation-vs-test selanjutnya tetap merujuk pada run historis 4 epoch.

**Metrik test set — checkpoint historis 4 epoch (threshold 0.50):**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | **0.8791** |
| Macro F1 | **0.8762** |
| Precision HS | **0.8552** |
| Recall HS | **0.8594** |
| F1 HS | **0.8573** |
| ROC-AUC | **0.9420** |
| PR-AUC | **0.9121** |

**Confusion matrix test — checkpoint historis 4 epoch (threshold 0.50):**

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **1007** (TN) | **120** (FP) |
| HS (1) | **116** (FN) | **709** (TP) |

**Validasi vs test (checkpoint historis 4 epoch saja):**

| Metrik | Validation (best checkpoint) | Test | Selisih (Test − Val) |
| :---- | ---: | ---: | ---: |
| Accuracy | 0.8847 | 0.8791 | −0.0056 |
| Macro F1 | 0.8818 | 0.8762 | −0.0056 |
| Precision HS | 0.8648 | 0.8552 | −0.0096 |
| Recall HS | 0.8617 | 0.8594 | −0.0023 |
| F1 HS | 0.8632 | 0.8573 | −0.0059 |
| ROC-AUC | 0.9414 | 0.9420 | +0.0006 |
| PR-AUC | 0.9075 | 0.9121 | +0.0046 |

Gap validation–test yang sangat kecil (≤ 0.0096) menunjukkan bahwa model tidak mengalami degradasi generalisasi yang berarti, meskipun validation loss naik akibat overfitting ringan. Ini terjadi karena checkpoint dipilih berdasarkan Macro F1, dan kualitas ranking probabilitas (ROC-AUC/PR-AUC) tetap stabil.

**Threshold tuning run historis 4 epoch (dipilih pada validation, diterapkan ke test):**

| Threshold | Val Macro F1 | Val Precision HS | Val Recall HS | Test Macro F1 | Test Precision HS | Test Recall HS |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 0.8809 | 0.8601 | 0.8653 | **0.8779** | 0.8549 | **0.8642** |
| 0.45 | 0.8809 | 0.8601 | 0.8653 | — | — | — |
| **0.50 (default)** | **0.8818** | 0.8648 | 0.8617 | 0.8762 | **0.8552** | 0.8594 |
| 0.55 | 0.8817 | 0.8666 | 0.8592 | — | — | — |
| 0.60 | 0.8816 | 0.8675 | 0.8580 | — | — | — |
| 0.65 | 0.8805 | 0.8681 | 0.8544 | — | — | — |

Untuk run historis 4 epoch, dengan aturan “pilih recall tertinggi selama Precision HS validation ≥ 0.85”, threshold **0.40** terpilih. Pada test, threshold 0.40 menghasilkan **Macro F1 0.8779**, **Precision HS 0.8549**, **Recall HS 0.8642**, dan confusion matrix TN=1006, FP=121, FN=112, TP=713. Dibandingkan threshold 0.50, operating point ini menangkap **4 ujaran kebencian tambahan** dengan biaya **1 false positive tambahan**—trade-off yang masuk akal untuk prioritas recall. Namun, untuk perbandingan antar-model pada Bab 7.3, digunakan threshold default 0.50 agar ketiga model dinilai pada operating point yang sama.

**Training History:** Plot `fig09_training_history_indobert.png` dan metrik test bagian ini merujuk pada run historis 4 epoch. Hasil validation run awal dan run ulang 10 epoch beserta diagnosisnya disajikan di Bab 6.3.6.

**Test Set Predictions (contoh):**

| No | Teks (dipotong, kata kasar disamarkan) | Aktual | Prediksi | P(HS) | Status |
| :---: | :---- | :---: | :---: | ---: | :--- |
| 1 | `USER USER USER Ga sembuh sembuh d***u nya mereka Kanda USER ...` | 1 | 1 | 1.000 | ✅ Benar (TP) |
| 2 | `Rezim anti islam..Sampai kpn kau zalimi ulama kami URL` | 1 | 1 | 1.000 | ✅ Benar (TP) |
| 3 | `Gimana klo hastagnya diganti dengan lengserkan jokowi` | 1 | 1 | 1.000 | ✅ Benar (TP) |
| 4 | `Di dalam katolik ada istilah inkulturasi, iman katolik diungkapkan atau ditampakkan dalam budaya setempat.` | 0 | 0 | 0.000 | ✅ Benar (TN) |
| 5 | `PAGELARAN BUDAYA MINANGKABAU 2018; Event Terspektakuler dan Terbesar yang dinantikan...` | 0 | 0 | 0.000 | ✅ Benar (TN) |
| 6 | `Udh Tambah Susah Nyari Kerja, Tapi TKA CiNa Bebas Masuk. Di Tambah PHK Di Berbagai Tempat. #2019GantiPresiden` | 0 | 1 | 1.000 | ❌ False Positive |
| 7 | `Menarik untuk menengok sikap institusi2 negara thdp tuduhan jokowi adalah komunis dan china.` | 0 | 1 | 1.000 | ❌ False Positive |
| 8 | `2019, jika SBY + PRABOWO menyatu melawan MEGA + JOKOWI, maka peristiwa 2004 akan terulang...` | 0 | 1 | 1.000 | ❌ False Positive |
| 9 | `Ancaman bom dari mata s****, juga lucu2an ya... #LUCULUCUAN` | 1 | 0 | 0.000 | ❌ False Negative |
| 10 | `Agama Islam, Kristen, Yahudi agama SEKSIS! Makanya perempuan dlm agama ini perlu kerja extra keras...` | 1 | 0 | 0.000 | ❌ False Negative |

**Analisis contoh:**

- **TP (1–3):** Model menangkap hinaan eksplisit (`d***u`), serangan berbasis agama (`rezim anti islam`), dan seruan politik agresif (`lengserkan jokowi`) dengan keyakinan tinggi.
- **TN (4–5):** Diskusi agama yang netral dan pengumuman acara budaya tidak dilabeli kebencian—model tidak sekadar menghukum kata “katolik” atau “budaya”.
- **FP (6–8):** Kritik kebijakan/analisis politik yang memuat nama tokoh dan kata identitas (`Cina`, `komunis`, `jokowi`, `prabowo`) sering dianggap kebencian. Model belum cukup membedakan *reported speech* dan analisis politik dari serangan langsung.
- **FN (9–10):** Slur yang dibingkai sebagai lelucon (`mata s****, lucu2an`) dan serangan terhadap agama yang dirumuskan sebagai opini (`agama SEKSIS`) lolos. Ini menunjukkan bahwa sarkasme, humor, dan serangan implisit masih menjadi titik lemah.

##### 7.2.3.1 Evaluasi Deskriptif Checkpoint Run Ulang 10 Epoch (Test Set)

> Evaluasi ini merupakan evaluasi deskriptif satu kali terhadap checkpoint IndoBERT run ulang 10 epoch. Test set yang sama sebelumnya telah digunakan untuk evaluasi checkpoint historis 4 epoch, sehingga hasil ini bukan estimasi holdout yang sepenuhnya independen. Test tidak digunakan untuk training, pemilihan checkpoint, maupun pemilihan threshold; threshold operasi berasal dari validation.

Evaluasi dijalankan pada 6 Desember 2026 setelah checkpoint dan threshold validation dikunci. Script `src/evaluate_indobert_final_test.py` memuat `models/indobert_10epoch_retrain.pt`, memverifikasi hash checkpoint terhadap artefak threshold, lalu melakukan inferensi satu kali pada `data/processed/test.csv`.

| Item | Nilai |
| :---- | :---- |
| Run | IndoBERT 10-epoch rerun, `lr=2e-5`, best epoch 8 |
| Checkpoint | `models/indobert_10epoch_retrain.pt` |
| SHA-256 checkpoint | `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0` |
| SHA-256 test | `487f4b2e21af92de2b34d629a0af5ed8e119998fb66ae3095177db479e192fd2` |
| Sampel test | 1.952 (1.127 Non-HS; 825 HS) |
| Perangkat | `cuda` — NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| Waktu inferensi | 17,71 detik (loop inferensi termasuk tokenisasi; tanpa pemuatan model) |
| Threshold validation | `0,0018426768947392702` (dibulatkan `0,00184268`) |
| Flag | `test_used_for_threshold_selection: false`; `test_previously_seen_for_historical_4epoch_checkpoint: true` |

**Operating point 1 — threshold default `0.50`:**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8745 |
| Macro F1 | 0.8703 |
| Precision HS | 0.8737 |
| Recall HS | 0.8218 |
| F1 HS | 0.8470 |
| ROC-AUC | 0.9397 |
| PR-AUC | 0.9150 |

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **1029** (TN) | **98** (FP) |
| HS (1) | **147** (FN) | **678** (TP) |

**Operating point 2 — threshold validation `0,00184268`:**

| Metrik | Nilai |
| :---- | ---: |
| Accuracy | 0.8760 |
| Macro F1 | 0.8732 |
| Precision HS | 0.8483 |
| Recall HS | 0.8606 |
| F1 HS | 0.8544 |
| ROC-AUC | 0.9397 |
| PR-AUC | 0.9150 |

| Aktual \ Prediksi | Non-HS (0) | HS (1) |
| :---- | ---: | ---: |
| Non-HS (0) | **1000** (TN) | **127** (FP) |
| HS (1) | **115** (FN) | **710** (TP) |

Dibandingkan threshold `0.50`, threshold validation menangkap **32 ujaran kebencian tambahan** (TP 710 vs 678) dengan biaya **29 false positive tambahan** (FP 127 vs 98). Recall HS naik dari 0.8218 menjadi 0.8606, Precision HS turun dari 0.8737 menjadi 0.8483, dan Macro F1 naik tipis dari 0.8703 menjadi 0.8732. Precision HS pada test di operating point ini berada sedikit di bawah target 0.85, meskipun precision pada validation untuk threshold yang sama adalah 0.8509. Pada threshold `0.50`, precision test 0.8737 tetapi recall test 0.8218.

**Perbandingan indikatif dengan hasil historis 4 epoch (bukan eksperimen independen):** Pada threshold `0.50`, checkpoint historis 4 epoch mencatat Macro F1 0.8762, Precision HS 0.8552, dan Recall HS 0.8594; checkpoint run ulang 10 epoch mencatat Macro F1 0.8703, Precision HS 0.8737, dan Recall HS 0.8218. Run ulang memiliki precision lebih tinggi (+0.0185) tetapi recall lebih rendah (−0.0376) dan Macro F1 sedikit lebih rendah (−0.0059). Selisih ini bersifat deskriptif karena kedua checkpoint dievaluasi pada test set yang sama yang telah pernah diperiksa; angka historis 4 epoch tetap menjadi dasar perbandingan tiga model di Bab 7.3.

**Artefak:** `results/indobert_10epoch_retrain_test_metrics.json` (metadata, kedua operating point, dan confusion matrix). Artefak threshold validation tidak diubah oleh evaluasi ini.

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan (test set, threshold 0.50; angka IndoBERT = checkpoint historis 4 epoch):**

| Model | Accuracy | Precision HS | Recall HS | F1 HS | Macro F1 | ROC-AUC | PR-AUC | Training Time | Inference Time (1.952 baris) |
| :---- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (LogReg + TF-IDF) | 0.8345 | 0.8031 | 0.8061 | 0.8046 | 0.8306 | 0.9147 | 0.8905 | **0.86 s** (CPU) | **0.071 s** (CPU) |
| Advanced (XGBoost + SVD-200) | 0.8289 | 0.8073 | 0.7818 | 0.7943 | 0.8239 | 0.9095 | 0.8936 | 42.21 s (CPU) | **0.003 s** (CPU) |
| **Deep Learning (IndoBERT, checkpoint historis 4 epoch)** | **0.8791** | **0.8552** | **0.8594** | **0.8573** | **0.8762** | **0.9420** | **0.9121** | 656.91 s (GPU RTX 3050) | 12.635 s (GPU) |

*Catatan: waktu training baseline mencakup fit TF-IDF + Logistic Regression, sedangkan advanced mencakup fit TF-IDF, TruncatedSVD, scaler, dan XGBoost. Waktu training dan inference diukur pada lingkungan yang berbeda (CPU untuk model klasik, GPU untuk IndoBERT). Inference time mencakup forward pass model, bukan tokenisasi/praproses teks. Untuk perbandingan adil pada perangkat yang sama, baseline dan advanced jauh lebih murah, sedangkan IndoBERT membutuhkan GPU untuk throughput yang wajar (6.47 ms/sample; lihat `results/indobert_inference_benchmark.json`). Hasil test deskriptif checkpoint run ulang 10 epoch tidak dimasukkan ke tabel ini karena test set sudah pernah dipakai untuk evaluasi historis; hasil tersebut dilaporkan terpisah di Bab 7.2.3.1.*

**Artefak:** Tabel di atas juga tersedia dalam bentuk mesin-terbaca di `results/final_test_metrics_summary.csv` dan `results/final_test_timings.csv`; metrik mentah per model ada di `results/final_test_metrics_classical.json` dan `results/final_test_metrics_indobert.json`. Rekap `results/metrics_summary.csv` tetap merujuk pada eksperimen tuning validation (Colab), bukan evaluasi test final.

**Visualisasi Perbandingan:**

![Perbandingan tiga model pada test set](docs/figures/fig07_perbandingan_test.png)

**Confusion Matrix Ketiga Model (Test Set):**

![Confusion matrix tiga model pada test set](docs/figures/fig08_confusion_matrix_test.png)

### 7.4 Analisis Hasil

**1. Model Terbaik pada evaluasi test historis:** **IndoBERT run 4 epoch** mencatat Macro F1 **0.8762**, ROC-AUC **0.9420**, PR-AUC **0.9121**, Precision HS **0.8552**, dan Recall HS **0.8594**; hasil ini unggul **+0.0456 Macro F1** dari baseline dan **+0.0523** dari advanced. Angka tersebut tetap menjadi hasil test historis dan dasar perbandingan tiga model. Checkpoint final run ulang 10 epoch memiliki evaluasi test deskriptif terpisah: Macro F1 0.8703, Precision HS 0.8737, dan Recall HS 0.8218 pada threshold 0.50; Macro F1 0.8732, Precision HS 0.8483, dan Recall HS 0.8606 pada threshold validation. Karena test yang sama telah dipakai untuk run historis, kedua set angka tidak boleh digabungkan sebagai eksperimen independen.

**2. Perbandingan dengan Baseline:** Baseline Logistic Regression tetap kompetitif (Macro F1 0.8306), membuktikan bahwa sinyal leksikal TF-IDF sangat kuat. Namun, baseline memiliki 160 false negative dan 163 false positive—masing-masing 19.4% dan 14.5% dari kelas aktualnya. IndoBERT menurunkan false negative menjadi 116 (−44) dan false positive menjadi 120 (−43), sehingga terjadi perbaikan di kedua jenis kesalahan, bukan sekadar trade-off. Advanced XGBoost justru sedikit lebih rendah dari baseline pada Macro F1 (0.8239 vs 0.8306) dan recall (0.7818 vs 0.8061), meskipun precision dan PR-AUC-nya sedikit lebih tinggi. Ini menunjukkan bahwa kompleksitas model tidak otomatis meningkatkan performa pada teks dengan sinyal leksikal kuat.

**3. Trade-off:** IndoBERT membutuhkan **656.91 detik** training GPU, sekitar **764×** lebih lama daripada baseline (0.86 detik) dan **15,6×** lebih lama daripada advanced (42.21 detik). Ukuran model 124.4 juta parameter juga jauh lebih besar daripada 10.000 fitur TF-IDF atau 206 fitur padat. Inference IndoBERT 12.635 detik untuk 1.952 baris pada GPU (6.47 ms/sample), sedangkan baseline 0.071 detik dan advanced 0.003 detik pada CPU. Untuk triase batch harian, biaya ini masih wajar jika dijalankan di GPU; untuk aplikasi real-time berlatensi rendah, model klasik lebih praktis. Rekomendasi: gunakan IndoBERT sebagai penyaring utama dan model klasik sebagai *fast fallback* atau *second opinion*.

**4. Error Analysis:** Pola kesalahan utama:

- **False positive (kritik sah dianggap kebencian):** kritik kebijakan yang memuat nama tokoh/identitas (`Cina`, `komunis`, `jokowi`, `prabowo`), analisis politik yang mengutip pernyataan pihak lain, dan cuitan dengan hashtag politik. Model bereaksi terhadap kombinasi token permukaan dan belum cukup memahami *reported speech* atau maksud argumentatif.
- **False negative (kebencian lolos):** slur yang dibingkai sebagai lelucon, serangan agama yang dirumuskan sebagai opini, sindiran halus, dan kebencian implisit tanpa kata kasar. Ini adalah kasus yang paling sulit karena sinyal kebencian tidak berada pada kata tunggal, melainkan pada pragmatik kalimat.
- **Implikasi etika:** false positive lebih berbahaya bagi kebebasan berpendapat (SDG 16.10), sedangkan false negative lebih berbahaya bagi keamanan ruang publik. Karena itu sistem harus digunakan sebagai *human-in-the-loop triage*, bukan penghapus otomatis. Threshold 0.40 pada IndoBERT sedikit menaikkan recall (0.8642) dengan precision tetap 0.8549, tetapi tetap perlu audit manusia.

**5. Audit Subgrup Pemerintahan (SDG 16):** Karena `is_gov` tidak dipakai sebagai fitur, subgroup ini berfungsi sebagai uji fairness eksternal. Hasil pada test set:

| Model | Subgrup | N | Macro F1 | Precision HS | Recall HS |
| :---- | :---- | ---: | ---: | ---: | ---: |
| Baseline | `is_gov=1` | 631 | 0.8609 | 0.8479 | 0.9268 |
| Baseline | `is_gov=0` | 1.321 | 0.8005 | 0.7636 | 0.7149 |
| Advanced | `is_gov=1` | 631 | 0.8340 | 0.8520 | 0.8592 |
| Advanced | `is_gov=0` | 1.321 | 0.8065 | 0.7710 | 0.7234 |
| **IndoBERT** | **`is_gov=1`** | 631 | **0.8896** | **0.8847** | **0.9296** |
| **IndoBERT** | **`is_gov=0`** | 1.321 | **0.8603** | **0.8311** | **0.8064** |

**Temuan:** Tidak ada bukti bahwa model lebih sering salah melabeli kritik pemerintahan sebagai kebencian. Sebaliknya, semua model memiliki Precision HS dan Macro F1 yang lebih tinggi pada subgrup `is_gov=1`—kemungkinan karena ujaran kebencian bertopik politik memiliki penanda leksikal yang lebih eksplisit dan komposisi label pada subgrup tersebut lebih mudah dipisahkan. Namun, subgrup `is_gov` hanya didekati dengan pencocokan kata kunci, ukurannya tidak seimbang (631 vs 1.321), dan bukan korpus khusus pemerintah. Hasil ini bersifat deskriptif, bukan bukti kausal; audit pada data pemerintah yang benar-benar terkurasi tetap diperlukan. Artefak: `results/subgroup_audit_test.csv`.

**6. Overfitting/Underfitting & Generalization Gap:**

| Model | Train | Validation | Test | Gap Val–Test |
| :---- | ---: | ---: | ---: | ---: |
| Baseline | 0.9301 (Macro F1) | 0.8428 | 0.8306 | −0.0122 |
| Advanced | 0.9978 (Macro F1) | 0.8324 | 0.8239 | −0.0085 |
| IndoBERT | 0.0353 (train loss) | 0.8818 (Macro F1) | 0.8762 | −0.0056 |

*Catatan: baris IndoBERT menampilkan train loss, bukan train Macro F1; kolom Gap tetap dihitung dari Macro F1 validation−test.*

Baseline menunjukkan gap train–validation 0.0873 dan validation–test 0.0122—gejala overfitting ringan pada ruang TF-IDF berdimensi tinggi, tetapi generalisasinya stabil. Advanced menunjukkan gap train–validation sangat besar (0.1654), indikasi overfitting ansambel pohon berkapasitas tinggi; gap validation–test kecil karena validation sudah menjadi batas generalisasi. IndoBERT menunjukkan overfitting pada loss (validation loss naik dari 0.3142 ke 0.6852), tetapi gap validation–test hanya 0.0056 pada Macro F1; artinya keputusan klasifikasi tetap general, meskipun probabilitasnya overconfident. Untuk produksi, kalibrasi probabilitas (mis. temperature scaling) perlu dipertimbangkan. Baris IndoBERT pada tabel ini merujuk checkpoint historis 4 epoch; run ulang 10 epoch memiliki hasil validation dan test deskriptif terpisah di Bab 7.2.3.1.

**7. Kesesuaian Inductive Bias:**

- **Baseline (linear):** Asumsi linearitas dan aditivitas terbukti cukup kuat untuk sinyal leksikal eksplisit, tetapi gagal menangkap negasi, sarkasme, dan interaksi kata. Bukti: banyak FN pada ujaran kebencian implisit dan FP pada kritik yang memuat kata pemicu.
- **Advanced (pohon):** Asumsi partisi sejajar sumbu pada ruang SVD tidak sepenuhnya cocok. SVD merotasi ruang TF-IDF, sehingga split pohon tidak lagi sejajar dengan kata asli; ini menjelaskan mengapa advanced tidak mengungguli baseline meskipun memiliki fitur gaya penulisan. SVD-200 memperbaiki, tetapi belum cukup.
- **Deep Learning (Transformer):** Asumsi self-attention dan positional encoding terbukti sesuai. Model mampu menurunkan FP dan FN secara bersamaan, serta unggul pada semua metrik. Namun, overconfidence pada probabilitas dan kesulitan pada sarkasme/humor menunjukkan bahwa inductive bias Transformer tetap terbatas oleh kualitas dan ukuran data.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi \[P\] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
| :---- | :---- | :---- | :---- |
| XGBoost awal (SVD-100) kalah dari baseline; hanya 23.45% varians TF-IDF yang tertangkap | **M** — desain representasi | Menambah komponen SVD menjadi 200 dan mengulang eksperimen representasi | Macro F1 validation naik dari 0.8222 → 0.8324 (+1.02%); Precision HS 0.8055 → 0.8229 |
| XGBoost dengan `max_depth=8` menunjukkan gap train–validation besar (0.9978 vs 0.8324) | **O** — kontrol overfitting | Early stopping (berhenti di iterasi 327), `reg_lambda=2.0`, `subsample=0.9`, `colsample_bytree=0.8` | Validation loss stabil; tidak ada divergensi; Macro F1 naik +1.02% |
| IndoBERT baseline (lr=5e-5, tanpa class weight) memiliki Recall HS rendah (0.8192; FN=149) | **O** — optimasi fine-tuning | Menurunkan lr ke 3e-5, menambah class weight, warmup 10%, weight decay 0.01, gradient clipping | Pada eksperimen Colab: Recall HS validation naik 0.8192 → 0.8811 (+6.19%); Macro F1 0.8645 → 0.8788 |
| Precision HS IndoBERT pada threshold 0.50 hanya 0.8442 pada validation awal (di bawah target 0.85) | **O/P** — optimasi & threshold | Menambah class weight, warmup, weight decay, gradient clipping; memindai threshold pada validation | Run historis 4 epoch mencapai validation 0.8648 dan test **0.8552** (threshold 0.50), **0.8549** (threshold 0.40). Run ulang final 10 epoch memiliki precision validation 0.8835 pada threshold 0.50 dan 0.8509 pada threshold final 0.00184268. Evaluasi test deskriptif menghasilkan precision 0.8737 (threshold 0.50) dan 0.8483 (threshold final), sehingga target 0.85 terpenuhi pada validation tetapi sedikit di bawah target pada test di operating point threshold validation. Test tidak dipakai untuk memilih threshold. |
| Baseline dan XGBoost menunjukkan precision di test lebih rendah daripada validation | **P** — evaluasi | Melaporkan test sebagai estimasi final dan tidak mengubah model setelah melihat test | Baseline precision 0.8031 (val 0.8119); advanced 0.8073 (val 0.8229); tidak ada klaim precision ≥ 0.85 untuk model klasik |
| Test Macro F1 IndoBERT 0.8762, hanya 0.0056 di bawah validation | **P → L** — evaluasi & data | Menyimpulkan bahwa kualitas data/label dan kalibrasi probabilitas adalah batas berikutnya, bukan arsitektur | Rekomendasi: anotasi ganda, kalibrasi suhu, dan audit subgrup `is_gov` pada pekerjaan lanjutan |
| Model final historis hanya 4 epoch dan belum memenuhi ketentuan 10 epoch; tuning 10 epoch menunjukkan lr 2e-5 terbaik di validation | **O** — optimasi fine-tuning | Retrain IndoBERT 10 epoch dengan lr 2e-5 (best epoch 8) sebagai checkpoint final; threshold dipilih dari validation; evaluasi test deskriptif dilaporkan terpisah dengan caveat test telah dipakai sebelumnya | Validation Macro F1 0.8736, Precision HS 0.8835; test deskriptif @0,50 Macro F1 0.8703, Precision HS 0.8737 — semua target tercapai |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model terbaik pada evaluasi test yang tersedia:** IndoBERT dari run historis 4 epoch mencatat Accuracy **0.8791**, Macro F1 **0.8762**, Precision HS **0.8552**, Recall HS **0.8594**, F1 HS **0.8573**, ROC-AUC **0.9420**, dan PR-AUC **0.9121**. Checkpoint final run ulang 10 epoch (`lr=2e-5`, epoch 8) kini juga memiliki evaluasi test deskriptif satu kali: pada threshold `0.50` Accuracy **0.8745**, Macro F1 **0.8703**, Precision HS **0.8737**, Recall HS **0.8218**, F1 HS **0.8470**, ROC-AUC **0.9397**, PR-AUC **0.9150** (TN=1.029, FP=98, FN=147, TP=678); pada threshold validation **0.00184268** Accuracy **0.8760**, Macro F1 **0.8732**, Precision HS **0.8483**, Recall HS **0.8606**, F1 HS **0.8544** (TN=1.000, FP=127, FN=115, TP=710). Karena test yang sama telah dipakai untuk evaluasi historis 4 epoch, hasil run ulang bersifat deskriptif dan bukan estimasi holdout yang sepenuhnya independen; test juga tidak dipakai untuk memilih checkpoint atau threshold. Pada validation, checkpoint final run ulang mencapai Macro F1 **0.8736**, Precision HS **0.8835**, Recall HS **0.8192**, dan threshold final **0.00184268** dengan Precision HS **0.8509** serta Recall HS **0.8519**.

**Alasan:** IndoBERT mampu memanfaatkan konteks dua arah dan prior bahasa Indonesia untuk menangkap negasi, sarkasme, dan implikasi yang tidak tertangkap oleh TF-IDF atau SVD. Model ini menurunkan false negative dari 160 (baseline) menjadi 116 dan false positive dari 163 menjadi 120, sehingga unggul pada kedua jenis kesalahan sekaligus—bukan sekadar trade-off precision–recall.

**Pencapaian Goals:**

| Goal | Target | Status |
| :---- | :---- | :---- |
| Pipeline bebas leakage | Tidak ada teks lintas split; transformasi fit hanya pada train | **Tercapai** (diverifikasi `assert` dan hash test) |
| Macro F1 test | ≥ 0.85 | **Tercapai**: IndoBERT historis 4 epoch 0.8762; run ulang 10 epoch 0.8703 (threshold 0.50) dan 0.8732 (threshold validation) pada evaluasi deskriptif |
| ROC-AUC test | ≥ 0.88 | **Tercapai** untuk ketiga model historis (0.9095–0.9420); run ulang 10 epoch 0.9397 pada evaluasi deskriptif |
| Precision HS | ≥ 0.85 | **Tercapai pada test historis run 4 epoch**: IndoBERT 0.8552 (threshold 0.50). Checkpoint final run ulang 10 epoch: precision validation 0.8835 (threshold 0.50) dan 0.8509 (threshold final 0.00184268); evaluasi test deskriptif 0.8737 (threshold 0.50) dan 0.8483 (threshold final), sedikit di bawah target pada operating point threshold validation |
| Perbandingan tiga model | Metrik, waktu, error analysis | **Tercapai** (Bab 7.2–7.4) |
| Kontribusi SDG 16 | Prototipe human-in-the-loop | **Tercapai sebagai prototipe CLI dan demo Streamlit** (`src/predict.py`, `demo/app.py`: probabilitas HS + flag `needs_human_review`); belum siap produksi |

### 8.2 Key Insights

**Insight dari Data:**

- Ujaran kebencian tidak identik dengan kata kasar: hanya 11.4% token HS yang berasal dari `abusive.csv`, sedangkan kosakata identitas dan politik (`cebong`, `komunis`, `cina`, `ahok`) lebih dominan. Deteksi berbasis kata kunci akan gagal menangkap sindiran dan konteks.
- Topik pemerintahan memiliki proporsi HS lebih tinggi (57.7% vs 35.1%), sehingga model berisiko bias menganggap diskusi politik sebagai kebencian. Namun, audit test set tidak menemukan penurunan precision pada `is_gov`: IndoBERT justru lebih tinggi pada subgrup pemerintahan (Precision HS 0.8847 vs 0.8311; Macro F1 0.8896 vs 0.8603). Temuan ini deskriptif karena subgrup tidak seimbang dan `is_gov` hanya pendekatan kata kunci.
- Cuitan HS cenderung lebih pendek dan memiliki rasio huruf kapital lebih tinggi, tetapi sebarannya sangat tumpang tindih; fitur gaya penulisan hanya berguna sebagai pelengkap.
- Dataset memiliki 8 tweet berlabel konflik dan 146 duplikat—cukup untuk mengubah skor evaluasi jika tidak dibersihkan sebelum split.

**Insight dari Modeling:**

- Baseline linear sangat kuat pada TF-IDF sparse: 0.8428 Macro F1 validation dan 0.8306 pada test. Model yang lebih kompleks tidak otomatis lebih baik.
- SVD 100 komponen terlalu agresif (23.45% varians); menaikkan ke 200 komponen memberi perbaikan terbesar pada XGBoost, sedangkan 300 komponen justru menambah noise.
- Fine-tuning IndoBERT memberi lompatan terbesar pada Macro F1 (+0.0456 dari baseline) dan menurunkan kedua jenis kesalahan (FP 120, FN 116), tetapi biaya komputasinya jauh lebih tinggi (656.91 detik GPU vs 0.86 detik CPU untuk baseline). Precision HS test historis mencapai 0.8552—tepat di atas target etis 0.85. Pada evaluasi deskriptif run ulang 10 epoch, precision test 0.8737 pada threshold 0.50 tetapi 0.8483 pada threshold validation, sehingga operating point tetap perlu dibahas.
- Threshold adalah tuas kebijakan, bukan sekadar hyperparameter: menggeser threshold dari 0.50 ke 0.60 menaikkan precision baseline dari 0.8031 ke 0.8540, tetapi mengorbankan recall dari 0.8061 ke 0.7164. Pada IndoBERT run historis 4 epoch, threshold 0.40 menaikkan recall menjadi 0.8642 dengan precision tetap 0.8549. Pada evaluasi test deskriptif run ulang final 10 epoch, threshold validation 0.00184268 menaikkan recall test dari 0.8218 (threshold 0.50) menjadi 0.8606, dengan precision turun dari 0.8737 menjadi 0.8483; precision validation pada threshold yang sama adalah 0.8509. Pergeseran ini bersifat deskriptif karena test telah dipakai untuk evaluasi historis 4 epoch.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
| :---- | :---- | :---- |
| **L** — Learning Problem | Memilih klasifikasi biner HS/Non-HS pada dataset Twitter Indonesia, dengan SDG 16 sebagai payung | Masalah nyata harus diterjemahkan menjadi target dan metrik yang dapat diukur; accuracy saja menyesatkan pada data tidak seimbang. |
| **M** — Model Design | Logistic Regression + TF-IDF, XGBoost + SVD + fitur gaya, IndoBERT | Setiap model membawa inductive bias berbeda; model linear unggul pada sinyal leksikal, Transformer unggul pada konteks. |
| **O** — Optimization | Grid Search, Randomized Search, early stopping, class weight, warmup, threshold tuning | Optimasi harus menggunakan validation/CV; test set tidak boleh dipakai untuk memilih model atau threshold. |
| **P** — Predict & Evaluate | Evaluasi test historis, lalu evaluasi deskriptif run ulang setelah keputusan dibekukan; confusion matrix, error analysis, perbandingan tiga model | Performa validation tidak selalu identik dengan test; test yang telah dipakai sebelumnya harus dilaporkan dengan caveat dan tidak dianggap holdout independen. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:** Proyek menghasilkan prototipe penyaring konten yang dapat memprioritaskan cuitan untuk ditinjau manusia. Sistem tidak dimaksudkan untuk menghapus konten secara otomatis, tetapi untuk mengurangi beban triase dan memberi sinyal awal kepada moderator. Pipeline-nya dapat diadaptasi ke kanal informasi pemerintah lain dengan data dan label yang sesuai.

**Kontribusi terhadap SDGs:** Secara tidak langsung, proyek mendukung **Target 16.10** dengan menyediakan alat yang dapat membantu menjaga ruang informasi publik dari ujaran kebencian tanpa membungkam kritik sah, dan **Target 16.7** dengan memungkinkan instansi publik menyerap aspirasi warga secara lebih inklusif. Audit subgrup `is_gov` pada test set tidak menemukan penurunan precision pada topik pemerintahan—IndoBERT justru memperoleh Precision HS 0.8847 pada subgrup tersebut—sehingga tidak ada indikasi awal bahwa model menghukum diskusi politik secara sistematis. Kontribusinya tetap terbatas: dataset bukan korpus khusus pemerintah, label berasal dari satu sumber, dan sistem belum diuji pada data produksi. Klaim “mengurangi ujaran kebencian” tidak dapat dibuat; yang dicapai adalah prototipe klasifikasi yang dapat diaudit.

**Pembelajaran yang didapat:** Tim belajar bahwa kualitas data—deduplikasi, penanganan label konflik, dan pencegahan leakage—sama pentingnya dengan pemilihan model. Tim juga belajar membaca metrik secara kritis: model dengan accuracy tinggi belum tentu adil pada kelas minoritas, dan threshold dapat mengubah karakter etika sistem secara signifikan. Terakhir, tim belajar mengelola eksperimen secara reproducible dengan seed, artefak metrik, dan pemisahan test set.

---

## 9. FUTURE WORK

> Tanda `[x]` menunjukkan **prioritas rekomendasi** untuk pengembangan berikutnya, bukan status pengerjaan.

**Data:**

- [x] Mengumpulkan lebih banyak data, terutama cuitan berbahasa daerah dan singkatan yang belum tercakup kamus.
- [x] Menambah variasi data dengan label dari anotator ganda untuk mengukur reliabilitas.
- [ ] Feature engineering lebih lanjut (mis. fitur sintaksis, emosi, dan target serangan).

**Model:**

- [ ] Mencoba arsitektur DL yang lebih kompleks (mis. IndoBERT-large, RoBERTa Indonesia, atau model multi-task untuk target dan kategori kebencian).
- [x] Hyperparameter tuning lebih ekstensif (mis. Bayesian optimization, Optuna).
- [x] Ensemble methods (menggabungkan IndoBERT dengan model klasik).
- [ ] Transfer learning dengan model yang lebih besar dan domain-adaptive pretraining pada data pemerintahan.

**Deployment:**

- [ ] Membuat API (FastAPI) untuk inferensi.
- [ ] Membuat web application (Streamlit/Gradio) untuk demo human-in-the-loop.
- [ ] Containerization dengan Docker.
- [ ] Deploy ke cloud (GCP/AWS) dengan monitoring drift.

**Optimization:**

- [ ] Model compression (pruning, quantization) untuk inferensi lebih cepat.
- [x] Improving inference speed (batch inference, FP16).
- [ ] Reducing model size (distilasi IndoBERT).

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** https://github.com/Ardhana-Hidayat/id-gov-hatespeech-classification

**Isi repository:**

- ✅ Notebook Jupyter dengan hasil running (`notebooks/01`–`05`; status eksekusi terakhir dicatat di README)
- ✅ Script Python modular (`src/check_data_preparation.py`, `src/download_data.py`, `src/text_preprocessing.py`, `src/predict.py`, `src/evaluate_classical_test.py`, `src/archive/evaluate_indobert_test.py`, `src/evaluate_indobert_validation.py`, `src/evaluate_indobert_final_test.py`, `src/train_indobert_10epoch_retrain.py`, `src/build_final_report_artifacts.py`, `src/build_report_pdf.py`, `src/subgroup_audit.py`, `src/measure_indobert_inference.py`)
- ✅ `requirements.txt` (rentang versi) dan `requirements-lock.txt` (versi lingkungan uji)
- ✅ `README.md` berisi laporan lengkap proyek ini, termasuk quickstart, cara unduh data, demo Streamlit, dan struktur folder
- ✅ Demo Streamlit (`demo/app.py`, `.streamlit/config.toml`) dengan checkpoint final dan disclaimer human-in-the-loop
- ✅ Laporan proyek ini (`README.md`) dan `EAS_Laporan_Proyek_ML_LMOP.pdf`
- ✅ Struktur folder terorganisir
- ✅ `.gitignore` (dataset besar, model weights, dan cache tidak di-upload; `split_manifest.json` tetap di-commit)

**Demo Streamlit:** `demo/app.py` menyediakan antarmuka dua panel (input/hasil) dengan tiga contoh, slider threshold, progress bar probabilitas, dan expander teks setelah preprocessing. Jalankan dengan `streamlit run demo/app.py` setelah mengaktifkan environment proyek.

![Demo Streamlit](docs/figures/fig14_demo_streamlit.png)

**Struktur folder:**

```text
id-gov-hatespeech-classification/
├── data/
│   ├── raw/                     # data.csv, new_kamusalay.csv, abusive.csv (tidak di-commit)
│   └── processed/               # train/val/test.csv (tidak di-commit) + split_manifest.json (di-commit)
├── .streamlit/
│   └── config.toml              # Tema demo Streamlit
├── notebooks/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 03_model_design_dl.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   └── 05_tuning_indobert_dl.ipynb
├── src/
│   ├── check_data_preparation.py
│   ├── download_data.py
│   ├── text_preprocessing.py
│   ├── predict.py
│   ├── evaluate_classical_test.py
│   ├── archive/
│   │   └── evaluate_indobert_test.py
│   ├── evaluate_indobert_validation.py
│   ├── evaluate_indobert_final_test.py
│   ├── train_indobert_10epoch_retrain.py
│   ├── build_eda_extra_figure.py
│   ├── build_final_report_artifacts.py
│   ├── build_report_pdf.py
│   ├── subgroup_audit.py
│   └── measure_indobert_inference.py
├── models/                      # checkpoint IndoBERT (tidak di-commit)
├── results/                     # metrik JSON/CSV dan prediksi test
├── docs/
│   ├── figures/                 # gambar laporan
│   ├── bab4-bab5-data-preparation.md
│   ├── bab6-model-design.md
│   ├── bab6-tuning-and-dl-design.md
├── EAS_Laporan_Proyek_ML_LMOP.pdf
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

### 10.2 Environment & Dependencies

**Python Version:** 3.14.7

**Main Libraries & Versions (lingkungan eksekusi):**

```text
numpy==2.5.4
pandas==3.1.1
scipy==1.18.1
scikit-learn==1.9.1
matplotlib==3.11.2
seaborn==0.13.2
xgboost==3.4.1
PySastrawi==1.2.1
torch==2.11.0+cu128
transformers==5.26.0
tokenizers==0.23.3
accelerate==1.16.0
huggingface-hub==2.5.0
jupyterlab==4.6.6
streamlit==1.68.0
```

`requirements.txt` menggunakan batas versi minimum agar dapat dipasang pada lingkungan lain. `requirements-lock.txt` mencatat versi utama lingkungan uji; untuk reproduksi persis, gunakan file lock tersebut. PDF laporan dapat dibangun ulang dengan `python src/build_report_pdf.py` (Chrome/Edge headless).

### 10.3 Reproducibility Checklist

- [x] Random seed 42 ditetapkan pada NumPy, scikit-learn, XGBoost, PyTorch, dan split data.
- [x] Notebook 01–05 tersedia dan dijalankan pada lingkungan uji; output eksekusi terakhir disimpan di notebook. Output `03_model_design_dl` dan `05_tuning_indobert_dl` adalah run reproduksi; angka otoritatif ada di `results/`.
- [x] Test set tidak dipakai saat training/tuning. Test dibaca dua kali untuk evaluasi (4 epoch dan 10 epoch deskriptif); item “test hanya dievaluasi sekali” tidak terpenuhi secara ketat dan dicatat di Bab 7.2.
- [x] Versi library tercatat di `requirements-lock.txt` dan Bab 10.2.
- [x] Dataset mentah dapat diunduh ulang via `src/download_data.py`; hash teks test dicatat di `data/processed/split_manifest.json` (di-commit).
- [x] Artefak metrik validation dan test disimpan di `results/`.
- [x] Model checkpoint disimpan lokal di `models/` dan tidak di-commit karena ukuran besar.
- [x] Prototipe triase human-in-the-loop tersedia via `src/predict.py` (baseline TF-IDF + flag `needs_human_review`).
- [x] Demo Streamlit tersedia via `demo/app.py` dengan checkpoint final, tiga contoh, slider threshold, dan disclaimer human-in-the-loop.
- [x] Laporan final tersedia dalam Markdown dan PDF (`EAS_Laporan_Proyek_ML_LMOP.pdf`).

**Perintah reproduksi (ringkas):**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements-lock.txt
python src/download_data.py
jupyter lab                     # jalankan notebook 01 → 05 secara berurutan
python src/check_data_preparation.py
python src/evaluate_classical_test.py
python src/archive/evaluate_indobert_test.py
python src/build_final_report_artifacts.py
python src/build_report_pdf.py
python src/predict.py "contoh teks yang akan diklasifikasi"
streamlit run demo/app.py
```

`evaluate_indobert_test.py` membutuhkan GPU (disarankan ≥ 6 GB VRAM) dan akan mengunduh `indobenchmark/indobert-base-p1` dari Hugging Face. Pada CPU, script tetap berjalan tetapi jauh lebih lambat.

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
| :---- | :---- | :---- | :---- |
| **1** | **L** — Learning Problem | Mengajukan ide, memilih dataset, studi literatur, merumuskan problem statement dan SDG 16 | Formulir ide dan proposal; ide disetujui |
| **2** | **L** — Data | Data understanding, EDA, cleaning, normalisasi, splitting 70/15/15 | Notebook 01–02; repo GitHub; **Checkpoint 1** |
| **3** | **M** — Model Design | Merancang dan melatih baseline Logistic Regression serta advanced XGBoost; analisis hypothesis space | Hasil validation baseline & advanced; **Checkpoint 2** |
| **4** | **M → O** | Tuning baseline; memperbaiki representasi XGBoost; desain dan training awal IndoBERT | Model DL berjalan end-to-end; notebook 04–05 |
| **5** | **O** — Optimization | Randomized Search XGBoost, early stopping, tuning IndoBERT (lr, class weight, warmup), plot loss/metric | Run IndoBERT 10 epoch untuk dua kandidat learning rate selesai dan dibandingkan; checkpoint run awal tidak tersedia, sehingga konfigurasi `2e-5` dijalankan ulang; threshold final validation berhasil dihitung, plot run ulang tersedia, dan evaluasi test deskriptif checkpoint run ulang selesai diverifikasi pada 6 Desember 2026 (hash `3f5fad44...047fc0`); asistensi **Checkpoint 3** tetap pending. |
| **6** | **P** — Predict & Evaluate | Evaluasi test historis dan evaluasi deskriptif checkpoint run ulang, perbandingan tiga model, error analysis, iterasi, kesimpulan, video, finalisasi repo | Laporan final, GitHub, video, presentasi |

---

## 12. PEMENUHAN RUBRIK PENILAIAN

| Komponen | Tahap | Bobot | Bukti |
| :---- | :---- | ---: | :---- |
| Orisinalitas ide & keterkaitan SDGs | L | 10% | Bab 2.2; formulir Lampiran B |
| Problem formulation, latar belakang & referensi | L | 10% | Bab 2.1, 3.1–3.3, daftar pustaka |
| Data understanding & preparation tanpa leakage | L | 10% | Bab 4–5; `split_manifest.json`; `assert` di notebook 02 |
| Model design baseline & advanced + justifikasi | M | 15% | Bab 6.1–6.2; hypothesis space & inductive bias |
| Model deep learning: arsitektur, training, plot loss/metric | M + O | 15% | Bab 6.3; `fig09_training_history_indobert.png`; notebook 05 |
| Optimization: tuning, regularisasi, perbandingan eksperimen | O | 10% | Bab 6.1.4, 6.2.4–6.2.5, 6.3.4–6.3.6 |
| Evaluasi: metrik, perbandingan 3 model, error analysis, iterasi | P | 20% | Bab 7.1–7.5 |
| Reproducibility: GitHub, README, requirements, struktur | — | 5% | Bab 10; repository publik |
| Video pembahasan & kualitas penulisan | — | 5% | Video disertakan saat pengumpulan; laporan ini |

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

**Referensi resmi:** [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**SDG utama yang dipilih:** **SDG 16 — Perdamaian, Keadilan, dan Kelembagaan yang Tangguh**.

| SDG | Nama (Indonesia) | Target yang Relevan | Arah Ide ML |
| :---- | :---- | :---- | :---- |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | 16.10 (akses informasi & kebebasan mendasar); 16.7 (pengambilan keputusan responsif, inklusif, partisipatif) | Deteksi ujaran kebencian dan hoaks pada teks media sosial; analisis sentimen kebijakan publik; deteksi fraud |

**Aturan ide yang dipatuhi:**

- Ide berasal dari mahasiswa, bukan menyalin contoh daftar SDG.
- Satu SDG utama dengan target yang jelas.
- Masalah nyata dan dapat dirumuskan sebagai tugas ML.
- Dataset publik dan legal digunakan; identitas pengguna telah dianonimkan.
- Ide layak dikerjakan dengan tiga model dalam enam minggu.

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE

| Komponen | Isian Mahasiswa |
| :---- | :---- |
| Nama / NIM | Ardhana Syah Hidayat (244311037) & Muhammad Adam Al-Kidri (244311050) |
| Judul ide | Analisis Klasifikasi Ujaran Kebencian pada Informasi Pemerintahan Indonesia di Media Sosial Menggunakan Machine Learning dan Deep Learning |
| SDG & target yang dipilih | **SDG 16** — Target **16.10** dan **16.7** |
| Masalah nyata yang diangkat | Ujaran kebencian dan bahasa kasar pada kolom komentar informasi pemerintah mengaburkan kritik/aspirasi warga, memicu polarisasi, dan menyulitkan instansi publik menyerap umpan balik yang sehat. |
| Tugas ML (Target & jenis tugas) | Supervised binary text classification. Target `HS`: 1 = hate speech, 0 = non-hate speech. |
| Objective & metrik utama | Meminimalkan binary cross-entropy; metrik utama Macro F1 ≥ 0.85, ROC-AUC ≥ 0.88, Precision HS ≥ 0.85. |
| Dataset (sumber, URL, ukuran, jenis data) | *Indonesian Abusive and Hate Speech Twitter Text* (Ibrohim & Budi, 2019), Kaggle `ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text`; 13.169 baris teks Indonesia; CSV; 1.77 MB + kamus 15.167 entri + leksikon 125 kata. |
| Rencana tiga model (baseline / advanced / deep learning) | 1) Logistic Regression + TF-IDF; 2) XGBoost + TruncatedSVD + 6 fitur gaya penulisan; 3) Fine-tuning IndoBERT (`indobenchmark/indobert-base-p1`). |
| Risiko & pertimbangan etika (bias, privasi) | False positive dapat menyensor kritik sah; false negative membiarkan kebencian lolos. Data dianonimkan (`USER`, `URL`). Mitigasi: Macro F1, Precision HS, threshold tuning, audit subgrup `is_gov`, dan human-in-the-loop. |
| Referensi awal (minimal 2) | Ibrohim & Budi (2019); Wilie et al. (2020). |

**Kriteria persetujuan dosen:**

- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu

---

## DAFTAR PUSTAKA

Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186).

Ibrohim, M. O., & Budi, I. (2019). Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter. In *Proceedings of the Third Workshop on Abusive Language Online* (pp. 46–57). Association for Computational Linguistics. https://doi.org/10.18653/v1/W19-3506

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., ... & Purwarianti, A. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. In *Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics* (pp. 843–857).
