# Bahan Asistensi Checkpoint 3 — IndoBERT

## Status

Materi sudah diperbarui berdasarkan run ulang final dan evaluasi threshold validation. Asistensi belum dicatat sebagai terlaksana; bagian catatan pertemuan di bawah tetap kosong sampai ada pertemuan dan bukti aktual.

## Ringkasan Eksperimen

| Run | Learning rate | Epoch terbaik | Validation Macro F1 | Precision HS (τ=0,50) | Recall HS (τ=0,50) | Validation loss | Waktu training | Checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 10 epoch awal | `2e-5` | 2 | 0,8764 | 0,8483 | 0,8689 | 0,3256 | 841,67 detik (Colab) | Tidak tersedia |
| 10 epoch awal | `3e-5` | 6 | 0,8753 | 0,8610 | 0,8495 | 0,9776 | 837,10 detik (Colab) | Tidak tersedia |
| 4 epoch historis | `3e-5` | 4 | 0,8818 | 0,8648 | 0,8617 | 0,6852 | 656,91 detik (RTX 3050) | `models/indobert_best.pt` |
| **10 epoch run ulang final** | **`2e-5`** | **8** | **0,8736** | **0,8835** | **0,8192** | **1,0810** | **1.581,47 detik (RTX 3050)** | **`models/indobert.pt`** |

Checkpoint run awal 10 epoch tidak ditemukan saat finalisasi. Satu-satunya checkpoint yang tersedia ketika itu, `models/indobert_best.pt`, terbukti berasal dari run historis 4 epoch (`lr=3e-5`) dan bukan checkpoint 10 epoch. Karena itu, konfigurasi terpilih `lr=2e-5` dijalankan ulang pada RTX 3050 6GB dengan seed 42, split yang sama, dan hiperparameter yang sama. Checkpoint final `models/indobert.pt` berasal dari run ulang ini (SHA-256 `3f5fad44...047fc0`), bukan salinan checkpoint run awal.

## Threshold Final (Validation Only)

Aturan: pilih Recall HS tertinggi dengan Precision HS validation minimal `0,85`, dievaluasi pada nilai unik probabilitas validation. Hasil dari `results/indobert_10epoch_threshold_validation.json`:

| Metrik | Nilai |
| :--- | ---: |
| Threshold terpilih | 0,00184268 |
| Precision HS | 0,8509 |
| Recall HS | 0,8519 |
| Macro F1 | 0,8713 |
| Confusion matrix | TN = 1.004, FP = 123, FN = 122, TP = 702 |

Target Precision HS `>= 0,85` tercapai pada validation (`target_met: true`). `test_set_used` bernilai `false`; test set tidak dijalankan ulang. Threshold yang sangat rendah mencerminkan distribusi probabilitas model dengan class weighting, bukan persentase data. Pada threshold default 0,50, checkpoint final run ulang memiliki Precision HS 0,8835 dan Recall HS 0,8192.

## Artefak untuk Dibahas

- Plot run awal 10 epoch: `figures/fig10_indobert_10epoch_loss.png` dan `figures/fig11_indobert_10epoch_metrics.png`.
- Plot run ulang final: `figures/fig12_indobert_10epoch_retrain_loss.png` dan `figures/fig13_indobert_10epoch_retrain_metrics.png`.
- Riwayat dan metrik run awal: `../results/dl_indobert_10epoch_val_metrics.json`.
- Riwayat dan metrik run ulang: `../results/dl_indobert_10epoch_retrain_val_metrics.json`.
- Threshold final: `../results/indobert_10epoch_threshold_validation.json`.
- Checkpoint final: `../models/indobert.pt`; artefak training: `../models/indobert_10epoch_retrain.pt`.
- Script retrain: `../src/train_indobert_10epoch_retrain.py`; script threshold: `../src/evaluate_indobert_validation.py`.

## Diagnosis dan Konfigurasi

- Run awal dan run ulang sama-sama menggunakan 10 epoch, batch size 16, AdamW (`weight_decay=0.01`), weighted Cross-Entropy, warmup 10%, gradient clipping 1.0, dan mixed precision saat CUDA tersedia.
- Run ulang final berjalan pada RTX 3050 6GB lokal (`cuda`), PyTorch 2.11.0+cu128, Transformers 5.26.0, dan Python 3.14.7. Run awal dilakukan pada GPU bawaan Google Colab; tipe GPU spesifik untuk run awal tidak diklaim.
- Train loss run ulang turun dari 0,4497 pada epoch 1 menjadi 0,0008 pada epoch 10; validation loss minimum 0,3165 pada epoch 2 lalu meningkat hingga 1,1333 pada epoch 10. Macro F1 validation memuncak pada epoch 8 (0,8736). Pola ini konsisten dengan overfitting; checkpoint epoch 8 dipilih karena Macro F1 tertinggi, bukan epoch terakhir.
- Run ulang tidak identik dengan run awal karena perbedaan environment dan nondeterminisme GPU. Metrik run ulang lebih rendah pada Macro F1, tetapi Precision HS pada threshold 0,50 lebih tinggi.
- Metrik test yang ada di laporan berasal dari run historis 4 epoch, bukan checkpoint 10 epoch awal maupun run ulang. Test set tidak boleh dianggap sebagai evaluasi checkpoint final run ulang.

## Poin untuk Konfirmasi Dosen/Asisten

1. Apakah run ulang `lr=2e-5` dapat dipakai sebagai checkpoint final, dengan catatan checkpoint run awal tidak tersedia, atau laporan sebaiknya mempertahankan checkpoint 4 epoch yang sudah memiliki metrik test?
2. Apakah aturan operating point “recall tertinggi dengan Precision HS validation minimal 0,85” sesuai untuk konteks moderasi? Threshold final 0,00184268 sangat rendah; apakah perlu kalibrasi probabilitas atau operating point yang lebih konservatif?
3. Setelah checkpoint dan threshold dikunci, apakah diperlukan evaluasi test baru untuk checkpoint run ulang? Test historis 4 epoch tidak boleh dianggap sebagai hasil checkpoint final run ulang.
4. Apakah diagnosis overfitting dan alasan memilih epoch 8 sudah memadai untuk Bab 6.5.6?

## Catatan Pertemuan — Isi Setelah Asistensi

- **Tanggal/waktu:** Belum dilakukan / belum dicatat.
- **Dosen/asisten:** Belum dicatat.
- **Masukan:** Belum dicatat.
- **Keputusan checkpoint/threshold:** Menunggu asistensi.
- **Tindak lanjut dan penanggung jawab:** Belum dicatat.
- **Bukti/tautan:** Belum tersedia.
