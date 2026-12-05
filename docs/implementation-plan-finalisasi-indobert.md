# Implementation Plan: Finalisasi IndoBERT Setelah Tuning 10 Epoch

**Status eksekusi:** Sebagian selesai. Plot sudah dibuat dan bahan asistensi disiapkan. Pemilihan threshold terblokir oleh kegagalan runtime lokal saat inference; asistensi belum dapat dinyatakan terlaksana tanpa pertemuan/bukti aktual.

## Ringkasan

Dua kandidat IndoBERT (`lr=2e-5` dan `lr=3e-5`) telah dilatih masing-masing selama 10 epoch. Kandidat final telah dipilih berdasarkan Validation Macro F1: `lr=2e-5`, checkpoint epoch 2, dan bobotnya telah dikonfirmasi tersimpan di `models/indobert.pt`. Implementasi plan ini tidak mencakup training ulang. Pekerjaan tersisa adalah menghasilkan plot dari riwayat aktual, memilih operating threshold menggunakan validation set, mengumpulkan hasil asistensi Checkpoint 3, dan memperbarui dokumentasi.

Test set telah digunakan untuk evaluasi historis checkpoint 4 epoch. Karena itu, hasil test historis tidak boleh dinyatakan sebagai evaluasi checkpoint 10 epoch; jangan gunakan test untuk memilih threshold atau mengubah checkpoint.

## Fakta dan Artefak Acuan

- Metrik dan riwayat kedua kandidat: `results/dl_indobert_10epoch_val_metrics.json`.
- Checkpoint final pilihan: `models/indobert.pt` — `lr=2e-5`, best epoch 2.
- Notebook eksperimen: `notebooks/05_tuning_indobert_dl.ipynb`.
- Laporan utama: `EAS_Laporan_Proyek_ML_LMOP.md`.
- Dokumentasi Bab 6: `docs/bab6-tuning-and-dl-design.md`.
- Rencana/checklist Minggu 13: `docs/implementation-plan-minggu-13.md`.
- Aturan operating point yang sudah digunakan proyek: pilih recall tertinggi dengan Precision HS validation minimal `0.85`.
- Tipe GPU Colab spesifik tidak tersedia; laporkan hanya GPU Google Colab (`cuda`) kecuali ada bukti runtime yang lebih rinci.

## Sasaran dan Kriteria Selesai

1. **Plot aktual tersedia:** Loss train/validation dan metrik validation per epoch kedua kandidat digambar dari riwayat JSON. Selesai; lihat dua file pada `docs/figures/`.
2. **Threshold terdokumentasi:** Script inferensi validation sudah disiapkan, tetapi belum menghasilkan keputusan karena eksekusi lokal gagal. Jangan tandai selesai sebelum `results/indobert_10epoch_threshold_validation.json` berhasil dibuat dari checkpoint final dan `val.csv`.
3. **Checkpoint 3 memiliki bukti:** Paket bahan asistensi tersedia pada `docs/checkpoint-3-indobert-assistance.md`; status pertemuan/bukti tetap pending.
4. **Dokumentasi konsisten:** Laporan utama, Bab 6, dan checklist sudah disinkronkan mengenai plot dan status terbuka; sinkronisasi threshold dan catatan asistensi menunggu penyelesaiannya.

## Rencana Implementasi

### Phase 1 — Artefak teknis

#### Plan 1.1 — Membuat plot riwayat dua kandidat

Gunakan `candidate_runs` dari `results/dl_indobert_10epoch_val_metrics.json`. Buat visualisasi yang membandingkan `lr=2e-5` dan `lr=3e-5`, dengan setidaknya:

- Training loss dan validation loss per epoch.
- Validation Macro F1, Precision HS, dan Recall HS per epoch.
- Garis referensi Precision HS `0.85`.
- Penanda epoch checkpoint Macro F1 terbaik pada masing-masing kandidat.

Simpan gambar ke `docs/figures/` dengan nama yang secara eksplisit menandakan hasil IndoBERT 10 epoch; jangan menimpa `fig9_training_history_indobert.png` yang merupakan hasil historis 4 epoch.

#### Plan 1.2 — Memilih threshold pada validation

Jalankan inferensi validation menggunakan bobot checkpoint terpilih `models/indobert.pt` dan pasangan train/validation yang sesuai. Jangan melatih ulang model. Evaluasi threshold di seluruh rentang probabilitas yang mungkin (`0–1`), idealnya pada nilai unik probabilitas prediksi, agar operating point yang memenuhi target tidak terlewat. Pilih recall tertinggi dengan syarat Precision HS `>= 0.85`; simpan threshold, Macro F1, precision, recall, confusion matrix, serta grid hasil ke artefak validation yang terpisah atau bagian yang jelas pada JSON hasil 10 epoch.

Jika checkpoint tidak dapat dimuat atau data validation yang cocok tidak tersedia, hentikan langkah ini dan catat prasyarat yang hilang; jangan menggantinya dengan prediksi test atau bobot kandidat yang berbeda.

### Phase 2 — Asistensi Checkpoint 3

#### Plan 2.1 — Menyiapkan bahan asistensi

Susun satu paket ringkas untuk dosen/asisten dari hasil tuning terbaru: tabel perbandingan kedua kandidat, plot, diagnosis overfitting, alasan memilih `2e-5`/epoch 2, hasil threshold validation, bobot final, dan keterbatasan bahwa test yang tersedia adalah hasil historis 4 epoch.

#### Plan 2.2 — Mencatat asistensi dan tindak lanjut

Setelah pertemuan, catat tanggal, peserta/asisten, ringkasan masukan, keputusan, dan tindak lanjut pada checklist/laporan. Jangan mengklaim Checkpoint 3 telah dilakukan sebelum ada konfirmasi dan catatan aktual. Jika masukan dosen mengubah checkpoint atau threshold, revisi artefak dan laporan sebelum menutup checklist.

### Phase 3 — Sinkronisasi laporan dan verifikasi

#### Plan 3.1 — Memperbarui dokumen proyek

Perbarui `EAS_Laporan_Proyek_ML_LMOP.md`, `docs/bab6-tuning-and-dl-design.md`, dan `docs/implementation-plan-minggu-13.md` agar menggunakan sumber hasil yang sama. Cantumkan:

- Metrik checkpoint terpilih berdasarkan validation.
- Threshold final dan trade-off dari validation, atau nyatakan target precision tidak tercapai.
- Tautan plot baru dan file metrik.
- Nama checkpoint final `models/indobert.pt`, konfigurasi `lr=2e-5`, serta epoch terbaik 2.
- Training time per kandidat (`841.67` dan `837.10` detik; total `1678.77` detik).
- Resource sebagai GPU Google Colab (`cuda`); jangan menyebut model GPU tertentu tanpa bukti.
- Metrik test 4 epoch hanya sebagai hasil historis, bukan evaluasi run terbaru.
- Status asistensi berdasarkan bukti aktual.

#### Plan 3.2 — Pemeriksaan akhir

Periksa bahwa gambar yang ditautkan memang berasal dari JSON run 10 epoch, threshold dihitung hanya dari validation, checkpoint yang dirujuk konsisten, semua klaim test diberi label run historis, dan seluruh perubahan lolos `git diff --check`.

## Task Breakdown

### Phase 1 — Artefak teknis

- [x] T001 [P] [Plan:1.1] Buat plot loss dan metrik validation untuk dua kandidat dari `results/dl_indobert_10epoch_val_metrics.json`, lalu simpan ke `docs/figures/` sebagai `fig10_indobert_10epoch_loss.png` dan `fig11_indobert_10epoch_metrics.png`.
- [ ] T002 [Plan:1.2] Jalankan `src/evaluate_indobert_validation.py` memakai `models/indobert.pt` dan `data/processed/val.csv`; simpan grid dan metrik terpilih ke `results/indobert_10epoch_threshold_validation.json`. **Terblokir:** inference lokal gagal akibat kendala runtime Torch/memori; perlu eksekusi pada runtime Colab/stabil sebelum menyatakan threshold.

### Phase 2 — Asistensi Checkpoint 3

- [x] T003 [Plan:2.1] Siapkan `docs/checkpoint-3-indobert-assistance.md` berisi tabel eksperimen, plot, diagnosis, alasan pemilihan checkpoint, status threshold yang masih pending, dan batasan hasil test historis.
- [ ] T004 [Plan:2.2] Setelah asistensi benar-benar berlangsung, catat tanggal, peserta, masukan, keputusan, dan tindak lanjut di `docs/implementation-plan-minggu-13.md` serta laporan EAS.

### Phase 3 — Sinkronisasi laporan dan verifikasi

- [x] T005 [Plan:3.1] Sinkronkan status plot, threshold yang masih pending, checkpoint, runtime/resource, batasan test, dan status asistensi di `EAS_Laporan_Proyek_ML_LMOP.md`, `docs/bab6-tuning-and-dl-design.md`, dan `docs/implementation-plan-minggu-13.md`.
- [x] T006 [Plan:3.2] Validasi sumber artefak yang tersedia, pastikan test tidak dipakai untuk tuning threshold, catat blocker inference secara eksplisit, dan jalankan `git diff --check`.

## Urutan dan Dependensi

| Task | Bergantung pada | Selesai bila |
|---|---|---|
| T001 | JSON hasil 10 epoch | Plot loss dan metrik kedua kandidat tersimpan dan sesuai riwayat JSON. |
| T002 | Checkpoint final dan data validation pasangan run | Threshold beserta metrik operating point berasal hanya dari validation, atau kendala dicatat eksplisit. |
| T003 | T001 dan hasil metrik yang tersedia; status threshold pending dicantumkan | Paket bahan asistensi siap dibahas dengan keterbatasan yang dinyatakan jelas. |
| T004 | T003 dan asistensi yang benar-benar terlaksana | Catatan aktual asistensi tersedia; status tidak lagi berupa rencana. |
| T005 | T001, status T002, dan status T004 | Tiga dokumen konsisten dan seluruh artefak terhubung; status yang belum selesai dinyatakan eksplisit. |
| T006 | T005 | Pemeriksaan fakta dan kebersihan diff lulus. |

## Requirement Mapping

| REQ ID | Deskripsi | Plan Items | Bukti penyelesaian |
|---|---|---|---|
| REQ-001 | Menghasilkan plot loss dan metrik per epoch dari run terbaru untuk kedua kandidat. | 1.1, 3.1, 3.2 | Gambar baru di `docs/figures/` dan referensi dalam Bab 6. |
| REQ-002 | Memilih operating threshold dari validation dengan Precision HS minimal 0.85 dan recall setinggi mungkin. | 1.2, 3.1, 3.2 | Grid threshold dan metrik validation tersimpan; bila tak ada threshold lolos, kegagalan target dilaporkan eksplisit. |
| REQ-003 | Menjalankan dan mendokumentasikan asistensi Checkpoint 3 berdasarkan hasil terkini. | 2.1, 2.2, 3.1 | Catatan tanggal, peserta, masukan, keputusan, dan tindak lanjut. |
| REQ-004 | Menyelaraskan Bab 6.3 dan dokumen terkait dengan artefak terbaru, sambil menjaga integritas interpretasi test historis. | 3.1, 3.2 | Laporan, Bab 6, checklist Minggu 13, dan hasil pemeriksaan akhir konsisten. |
