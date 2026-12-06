# Panduan Evaluasi Final IndoBERT dan Finalisasi Laporan

Dokumen ini memandu evaluasi inferensi satu kali untuk checkpoint IndoBERT hasil
run ulang 10 epoch, lalu sinkronisasi hasilnya ke laporan. Evaluasi menggunakan
test set yang sama dengan evaluasi historis checkpoint 4 epoch. Karena itu,
hasilnya bersifat deskriptif dan bukan estimasi holdout yang sepenuhnya
independen.

## Status dan Batas Evaluasi

- Checkpoint yang dimaksud: `models\indobert_10epoch_retrain.pt`
  (`lr=2e-5`, best epoch 8).
- Hash checkpoint yang diharapkan:
  `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`.
- Hash checkpoint harus cocok dengan `checkpoint_sha256` pada
  `results\indobert_10epoch_threshold_validation.json`. Script memeriksa
  kecocokan ini sebelum membaca data test.
- Threshold operasi berasal dari validation dan dimuat dari JSON threshold;
  test tidak digunakan untuk memilih checkpoint maupun threshold.
- Jalankan evaluasi ini hanya satu kali. Jangan gunakan hasil test untuk
  mengubah model, memilih threshold baru, atau mengklaim generalisasi independen.
- Evaluasi belum dianggap selesai sebelum file hasil JSON berhasil dibuat dan
  diperiksa.

## Prasyarat

Jalankan dari root repository pada runtime dengan GPU CUDA dan memori yang
memadai. Workstation CPU-only dengan memori bebas sekitar 0,37 GB tidak
memadai untuk evaluasi ini.

Pastikan input berikut tersedia:

| Input | Fungsi |
|---|---|
| `src\evaluate_indobert_final_test.py` | Script inferensi dan perhitungan metrik |
| `models\indobert_10epoch_retrain.pt` | Checkpoint final run ulang |
| `data\processed\test.csv` | Data test dengan kolom `text_clean_contextual` dan `HS` |
| `results\indobert_10epoch_threshold_validation.json` | Threshold yang dipilih hanya dari validation |

Script memerlukan PyTorch, Transformers, NumPy, pandas, dan scikit-learn.
Tokenizer dan konfigurasi model `indobenchmark/indobert-base-p1` juga harus
tersedia di cache atau dapat diunduh pada runtime.

## Menjalankan Evaluasi

Buka PowerShell pada direktori root repository, lalu verifikasi CUDA:

```powershell
python -c "import torch; print('CUDA tersedia:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'tidak tersedia')"
```

Lanjutkan hanya jika `CUDA tersedia: True` dan GPU dikenali. Pastikan hasil
belum ada agar tidak menimpa evaluasi yang sebelumnya sudah dijalankan:

```powershell
if (Test-Path .\results\indobert_10epoch_retrain_test_metrics.json) {
    throw "File hasil sudah ada. Jangan evaluasi ulang sebelum memeriksa hasil yang ada."
}
```

Jalankan script dengan batch size 8 (nilai default yang konservatif):

```powershell
python .\src\evaluate_indobert_final_test.py `
  --checkpoint .\models\indobert_10epoch_retrain.pt `
  --test-data .\data\processed\test.csv `
  --threshold-results .\results\indobert_10epoch_threshold_validation.json `
  --output .\results\indobert_10epoch_retrain_test_metrics.json `
  --batch-size 8

if ($LASTEXITCODE -ne 0) {
    throw "Evaluasi gagal. Jangan mengklaim hasil; periksa pesan error dan input."
}
```

Script tidak melakukan training. Sebelum inferensi, script memeriksa keberadaan
input, hash checkpoint, status threshold validation (`target_met`), dan bahwa
threshold tidak dipilih menggunakan test. Jika pemeriksaan gagal, hentikan
proses dan selidiki penyebabnya; jangan menonaktifkan pemeriksaan atau
menggantinya dengan threshold hasil test.

Hasil ditulis ke
`results\indobert_10epoch_retrain_test_metrics.json`. Secara default script
membatasi batch size CPU menjadi maksimum 4, tetapi evaluasi yang dimaksud di
sini harus dijalankan pada CUDA.

## Memeriksa Hasil

Tampilkan ringkasan metadata dan kedua operating point:

```powershell
$result = Get-Content .\results\indobert_10epoch_retrain_test_metrics.json -Raw |
    ConvertFrom-Json

$result | Select-Object run_label, device, checkpoint_sha256, test_data_sha256,
    test_samples, inference_seconds, validation_threshold,
    test_used_for_threshold_selection

$result.metrics_at_default_threshold_0_5
$result.metrics_at_validation_selected_threshold
```

Pastikan:

- `device` bernilai `cuda`.
- `checkpoint_sha256` sama dengan hash checkpoint yang diharapkan dan hash pada
  artefak threshold validation.
- `test_samples` sama dengan jumlah baris pada `test.csv` (split proyek saat
  ini diharapkan berisi 1.952 sampel).
- `test_used_for_threshold_selection` bernilai `false`.
- Kedua kelompok metrik tersedia: threshold default `0.50` dan threshold yang
  dipilih dari validation.
- Tiap kelompok metrik memuat accuracy, macro F1, precision/recall/F1 kelas HS,
  ROC-AUC, PR-AUC, serta confusion matrix (TN, FP, FN, TP).
- `test_previously_seen_for_historical_4epoch_checkpoint` bernilai `true`;
  caveat ini harus tetap menyertai interpretasi hasil.

Jika file hasil tidak dibuat, metadata tidak cocok, atau evaluasi gagal,
**jangan** salin angka dari checkpoint historis 4 epoch untuk mengisi hasil
run ulang. Catat kegagalan dan perbaiki lingkungan/input sebelum melanjutkan.

## Finalisasi Laporan

Gunakan JSON hasil sebagai satu-satunya sumber angka test run ulang. Jangan
menulis angka perkiraan atau memindahkan metrik historis seolah-olah berasal
dari checkpoint 10 epoch.

### 1. Pertahankan Pemisahan Hasil Historis dan Run Ulang

Pada Bab 7.2.3 di `EAS_Laporan_Proyek_ML_LMOP.md`:

- Pertahankan hasil test checkpoint historis 4 epoch dengan label historis.
- Tambahkan subbagian terpisah untuk **evaluasi deskriptif checkpoint run ulang
  10 epoch**.
- Laporkan dua operating point secara terpisah:
  1. threshold default `0.50`;
  2. threshold validation yang dibaca dari JSON hasil.
- Untuk keduanya, cantumkan metrik dan confusion matrix dari JSON.
- Catat checkpoint/hash, jumlah sampel, perangkat, serta waktu inferensi.
- Jangan menggabungkan hasil ini ke tabel yang menyiratkan semua model diuji
  dalam eksperimen baru yang independen. Jika menampilkan perbandingan historis,
  beri label dan caveat yang jelas.

Gunakan caveat berikut atau redaksi setara:

> Evaluasi ini merupakan evaluasi deskriptif satu kali terhadap checkpoint
> IndoBERT run ulang 10 epoch. Test set yang sama sebelumnya telah digunakan
> untuk evaluasi checkpoint historis 4 epoch, sehingga hasil ini bukan estimasi
> holdout yang sepenuhnya independen. Test tidak digunakan untuk training,
> pemilihan checkpoint, maupun pemilihan threshold; threshold operasi berasal
> dari validation.

### 2. Sinkronkan Bab 6 dan Dokumen Pendukung

- Pada `docs\bab6-tuning-and-dl-design.md`, pertahankan metrik validation
  run ulang sebagai hasil Bab 6. Jika menambahkan hasil test, beri rujukan
  silang ke Bab 7 dan nyatakan caveat; jangan mengganti metrik validation
  dengan metrik test.
- Pada `docs\checkpoint-3-indobert-assistance.md`, tambahkan hasil aktual
  setelah evaluasi berhasil. Pertahankan pemisahan antara keputusan pengguna
  dan masukan/persetujuan resmi dosen atau asisten.
- Pada `docs\implementation-plan-minggu-13.md` dan
  `docs\implementation-plan-finalisasi-indobert.md`, tandai evaluasi test
  selesai hanya setelah JSON hasil diverifikasi; catat tanggal eksekusi dan
  hash checkpoint.
- Perbarui ringkasan kesimpulan EAS agar menyebut run ulang memiliki evaluasi
  test deskriptif, bukan lagi "belum dievaluasi". Jangan menghapus caveat
  test historis.

Jangan mengubah artefak validation atau threshold (`results\*val*.json` dan
`results\indobert_10epoch_threshold_validation.json`) sebagai bagian dari
finalisasi hasil test. Jangan memakai test untuk memilih ulang threshold.

### 3. Pemeriksaan Akhir Dokumen

- Pastikan semua angka Bab 7 cocok dengan
  `results\indobert_10epoch_retrain_test_metrics.json`.
- Pastikan hasil historis 4 epoch tetap berlabel historis.
- Pastikan threshold validation sama dengan nilai di artefak threshold dan
  JSON test.
- Pastikan provenance checkpoint memakai hash yang sama.
- Pastikan caveat test sebelumnya digunakan terlihat di Bab 7 dan kesimpulan.
- Periksa tautan/rujukan artefak dan jalankan dari root repository:

```powershell
git diff --check
```

## Checklist Penyelesaian

- [ ] Runtime CUDA dan seluruh input terverifikasi.
- [ ] Evaluasi inferensi dijalankan satu kali memakai
      `models\indobert_10epoch_retrain.pt`.
- [ ] JSON hasil dibuat dan metadata, hash, jumlah sampel, serta metrik
      diverifikasi.
- [ ] Bab 7 menampilkan hasil run ulang terpisah dari hasil historis.
- [ ] Bab 6, kesimpulan EAS, bahan asistensi, dan checklist diperbarui tanpa
      mengubah artefak validation.
- [ ] Caveat penggunaan test historis dan tanggal evaluasi tercatat.
- [ ] `git diff --check` lulus.
