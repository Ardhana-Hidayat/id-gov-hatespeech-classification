# Bahan Asistensi Checkpoint 3 — IndoBERT

## Status

Materi sudah disiapkan berdasarkan run IndoBERT terbaru. Asistensi belum dicatat sebagai terlaksana; bagian catatan pertemuan di bawah diisi setelah diskusi aktual dengan dosen/asisten.

## Ringkasan Eksperimen

| Learning rate | Epoch terbaik (Macro F1) | Validation Macro F1 | Precision HS | Recall HS | Validation loss | Waktu training |
|---:|---:|---:|---:|---:|---:|---:|
| `2e-5` | 2 | **0,8764** | 0,8483 | **0,8689** | **0,3256** | 841,67 detik |
| `3e-5` | 6 | 0,8753 | **0,8610** | 0,8495 | 0,9776 | 837,10 detik |

Model terpilih sementara adalah `lr=2e-5`, epoch 2, karena memperoleh Validation Macro F1 tertinggi. Bobot tersimpan di `models/indobert.pt`. Pada threshold bawaan 0,50, Precision HS-nya 0,8483, sedikit di bawah target 0,85.

## Artefak untuk Dibahas

- Plot train/validation loss kedua kandidat: `figures/fig10_indobert_10epoch_loss.png`.
- Plot validation Macro F1, Precision HS, dan Recall HS: `figures/fig11_indobert_10epoch_metrics.png`.
- Riwayat dan metrik run: `../results/dl_indobert_10epoch_val_metrics.json`.
- Checkpoint pilihan: `../models/indobert.pt`.
- Script pemilihan threshold validation: `../src/evaluate_indobert_validation.py`.

**Threshold final belum ditetapkan.** Evaluasi ulang probabilitas checkpoint pada `val.csv` perlu dijalankan untuk memilih recall tertinggi dengan syarat Precision HS `>= 0,85`. Eksekusi lokal belum berhasil karena runtime Torch lokal tidak dapat menyelesaikan inference; tidak ada threshold yang diklaim dari percobaan tersebut. Test set tidak digunakan untuk threshold.

## Diagnosis dan Konfigurasi

- Kedua kandidat dilatih 10 epoch, batch size 16, AdamW (`weight_decay=0.01`), weighted Cross-Entropy, warmup 10%, gradient clipping 1.0, dan mixed precision saat CUDA tersedia.
- Training loss `lr=2e-5` turun dari 0,4570 ke 0,0011; validation loss terbaik 0,3256 terjadi pada epoch 2 lalu meningkat hingga 1,1923 pada epoch 10. Ini menunjukkan indikasi overfitting dan mendukung pemilihan checkpoint epoch 2.
- Run dilakukan pada GPU Google Colab (`cuda`); tipe GPU spesifik untuk run ini tidak diklaim.
- Metrik test yang ada di laporan berasal dari run historis 4 epoch, bukan checkpoint 10 epoch.

## Poin untuk Konfirmasi Dosen/Asisten

1. Apakah checkpoint `lr=2e-5`, epoch 2, dapat dipertahankan sebagai model final berdasarkan Macro F1 tertinggi, sambil melaporkan Precision HS default 0,8483?
2. Apakah aturan operating point “recall tertinggi dengan Precision HS validation minimal 0,85” sesuai untuk konteks moderasi ujaran kebencian?
3. Setelah checkpoint dan threshold dikunci, apakah diperlukan evaluasi test baru untuk checkpoint 10 epoch? Test historis tidak boleh dianggap sebagai hasil model terbaru.
4. Apakah diagnosis overfitting dan alasan tidak memakai epoch terakhir sudah memadai untuk Bab 6.3?

## Catatan Pertemuan — Isi Setelah Asistensi

- **Tanggal/waktu:** Belum dilakukan / belum dicatat.
- **Dosen/asisten:** Belum dicatat.
- **Masukan:** Belum dicatat.
- **Keputusan checkpoint/threshold:** Menunggu asistensi dan penyelesaian evaluasi validation.
- **Tindak lanjut dan penanggung jawab:** Belum dicatat.
- **Bukti/tautan:** Belum tersedia.
