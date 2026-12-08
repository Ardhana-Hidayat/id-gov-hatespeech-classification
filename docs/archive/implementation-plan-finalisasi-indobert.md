# Implementation Plan: Finalisasi IndoBERT Setelah Tuning 10 Epoch

**Status eksekusi:** Selesai untuk artefak teknis dan dokumentasi. Checkpoint run awal 10 epoch tidak tersedia; konfigurasi terpilih dijalankan ulang, threshold validation berhasil dihitung, dan evaluasi test deskriptif satu kali selesai dijalankan serta diverifikasi pada 6 Desember 2026. Asistensi Checkpoint 3 tetap pending sampai ada pertemuan dan bukti aktual.

## Ringkasan

Dua kandidat IndoBERT (`lr=2e-5` dan `lr=3e-5`) telah dilatih masing-masing selama 10 epoch pada run awal. Kandidat final run awal adalah `lr=2e-5`, checkpoint epoch 2 (Validation Macro F1 `0,8764`). Checkpoint run awal tidak ditemukan di workspace saat finalisasi; satu-satunya checkpoint yang tersedia ketika itu, `models/indobert_best.pt`, terbukti berasal dari run historis 4 epoch.

Untuk menyelesaikan evaluasi threshold tanpa memakai test set, konfigurasi terpilih `lr=2e-5` dijalankan ulang pada RTX 3050 6GB dengan seed 42 dan split yang sama. Checkpoint final `models/indobert.pt` berasal dari run ulang ini; checkpoint terbaiknya berada pada epoch 8 dengan Validation Macro F1 `0,8736`. Threshold validation final adalah `0,00184268` dengan Precision HS `0,8509`, Recall HS `0,8519`, dan Macro F1 `0,8713`; target Precision HS `>= 0,85` tercapai pada validation.

Test set tidak digunakan untuk memilih threshold atau checkpoint. Setelah keduanya dibekukan, checkpoint run ulang dievaluasi satu kali secara deskriptif pada test yang sama pada 6 Desember 2026. Karena test telah dipakai untuk run historis 4 epoch, hasil ini bukan estimasi holdout yang sepenuhnya independen. Metrik test komparatif di laporan utama tetap berasal dari run historis 4 epoch dan diberi label historis.

## Fakta dan Artefak Acuan

- Metrik dan riwayat run awal 10 epoch: `results/dl_indobert_10epoch_val_metrics.json`.
- Metrik dan riwayat run ulang final: `results/dl_indobert_10epoch_retrain_val_metrics.json`.
- Threshold validation final: `results/indobert_10epoch_threshold_validation.json`.
- Hasil test deskriptif run ulang: `results/indobert_10epoch_retrain_test_metrics.json` (6 Desember 2026; 1.952 sampel; `device: cuda`).
- Checkpoint final: `models/indobert.pt` — run ulang `lr=2e-5`, best epoch 8; SHA-256 `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`.
- Artefak training run ulang: `models/indobert_10epoch_retrain.pt`.
- Checkpoint historis 4 epoch: `models/indobert_best.pt` — tidak dipakai sebagai model final.
- Notebook eksperimen run awal: `notebooks/05_tuning_indobert_dl.ipynb`.
- Script retrain: `src/train_indobert_10epoch_retrain.py`.
- Script threshold: `src/evaluate_indobert_validation.py`.
- Script evaluasi test deskriptif: `src/evaluate_indobert_final_test.py`.
- Plot run awal: `docs/figures/fig10_indobert_10epoch_loss.png` dan `docs/figures/fig11_indobert_10epoch_metrics.png`.
- Plot run ulang: `docs/figures/fig12_indobert_10epoch_retrain_loss.png` dan `docs/figures/fig13_indobert_10epoch_retrain_metrics.png`.
- Laporan utama: `EAS_Laporan_Proyek_ML_LMOP.md`.
- Dokumentasi Bab 6: `docs/bab6-tuning-and-dl-design.md`.
- Rencana/checklist Minggu 13: `docs/implementation-plan-minggu-13.md`.
- Bahan asistensi: `docs/checkpoint-3-indobert-assistance.md`.
- Aturan operating point: pilih recall HS tertinggi dengan Precision HS validation minimal `0,85`.
- Test set: digunakan untuk checkpoint historis 4 epoch, lalu satu kali secara deskriptif untuk checkpoint run ulang setelah keputusan dibekukan (6 Desember 2026); hasil run ulang bukan holdout independen.

## Sasaran dan Kriteria Selesai

1. **Plot aktual tersedia:** Plot run awal (`fig10`, `fig11`) dan plot run ulang (`fig12`, `fig13`) tersedia. Selesai.
2. **Threshold terdokumentasi:** `results/indobert_10epoch_threshold_validation.json` dibuat dari inference `models/indobert.pt` terhadap `data/processed/val.csv`; `test_set_used` bernilai `false`. Selesai.
3. **Checkpoint 3 memiliki bukti:** Paket bahan asistensi tersedia; status pertemuan/bukti tetap pending. Belum selesai.
4. **Dokumentasi konsisten:** Laporan utama, Bab 6, checklist Minggu 13, dan bahan asistensi memakai angka run ulang untuk klaim final serta tetap memisahkan hasil test historis 4 epoch. Selesai.
5. **Evaluasi test deskriptif diverifikasi:** `results/indobert_10epoch_retrain_test_metrics.json` dibuat dari satu kali inferensi checkpoint run ulang, memuat `device: cuda`, 1.952 sampel, hash checkpoint yang cocok, flag threshold yang benar, dan kedua operating point. Selesai pada 6 Desember 2026.

## Rencana Implementasi

### Phase 1 — Artefak teknis

#### Plan 1.1 — Membuat plot riwayat dua kandidat

Selesai. Plot run awal membandingkan `lr=2e-5` dan `lr=3e-5` dari `candidate_runs` pada `results/dl_indobert_10epoch_val_metrics.json`. Plot run ulang menampilkan satu kandidat `lr=2e-5` dari `results/dl_indobert_10epoch_retrain_val_metrics.json`.

#### Plan 1.2 — Memilih threshold pada validation

Selesai melalui run ulang karena checkpoint run awal tidak tersedia. Run ulang hanya memakai train/validation, tidak menyentuh test. Threshold dievaluasi pada nilai unik probabilitas validation; titik terpilih memenuhi Precision HS `>= 0,85` dan memaksimalkan Recall HS. Hasil lengkap beserta grid disimpan di `results/indobert_10epoch_threshold_validation.json`.

### Phase 2 — Asistensi Checkpoint 3

#### Plan 2.1 — Menyiapkan bahan asistensi

Selesai. `docs/checkpoint-3-indobert-assistance.md` memuat tabel run awal, run historis 4 epoch, run ulang final, threshold, hasil test deskriptif beserta caveat, diagnosis overfitting, dan pertanyaan untuk dosen/asisten.

#### Plan 2.2 — Mencatat asistensi dan tindak lanjut

Belum selesai. Jangan mencatat tanggal, peserta, masukan, keputusan, atau bukti sebelum asistensi benar-benar berlangsung dan pengguna mengonfirmasi.

### Phase 3 — Sinkronisasi laporan dan verifikasi

#### Plan 3.1 — Memperbarui dokumen proyek

Selesai. `EAS_Laporan_Proyek_ML_LMOP.md`, `docs/bab6-tuning-and-dl-design.md`, `docs/implementation-plan-minggu-13.md`, dan `docs/checkpoint-3-indobert-assistance.md` menggunakan angka run ulang untuk checkpoint/threshold final, sementara metrik test 4 epoch tetap diberi label historis. Hasil test deskriptif run ulang ditambahkan sebagai bagian terpisah di Bab 7.2.3.1.

#### Plan 3.2 — Pemeriksaan akhir

Selesai. JSON hasil test divalidasi (device, hash, jumlah sampel, flag, kedua operating point), provenance checkpoint dicatat, test tidak dipakai untuk threshold, dan `git diff --check` dijalankan sebelum commit.

### Phase 4 — Evaluasi test deskriptif

#### Plan 4.1 — Menjalankan evaluasi satu kali

Selesai pada 6 Desember 2026. Evaluasi dijalankan setelah CUDA, input, hash checkpoint, serta ketiadaan file hasil diverifikasi. `src/evaluate_indobert_final_test.py` dijalankan satu kali dengan checkpoint `models/indobert_10epoch_retrain.pt`, test `data/processed/test.csv`, threshold dari `results/indobert_10epoch_threshold_validation.json`, dan `--batch-size 8`; hasil ditulis ke `results/indobert_10epoch_retrain_test_metrics.json`.

#### Plan 4.2 — Memverifikasi hasil

Selesai. JSON mencatat `device: cuda`, 1.952 sampel, hash checkpoint `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`, `test_used_for_threshold_selection: false`, `test_previously_seen_for_historical_4epoch_checkpoint: true`, serta metrik lengkap pada threshold 0,50 dan threshold validation 0,00184268. Angka hasil dipakai di Bab 7.2.3.1 dengan caveat test yang telah dipakai run historis.

## Task Breakdown

### Phase 1 — Artefak teknis

- [x] T001 [P] [Plan:1.1] Buat plot loss dan metrik validation run awal dan run ulang, lalu simpan ke `docs/figures/` sebagai `fig10`/`fig11` (run awal) dan `fig12`/`fig13` (run ulang).
- [x] T002 [Plan:1.2] Jalankan `src/evaluate_indobert_validation.py` memakai `models/indobert.pt` dan `data/processed/val.csv`; simpan grid dan metrik terpilih ke `results/indobert_10epoch_threshold_validation.json`. **Catatan:** `models/indobert.pt` adalah checkpoint run ulang `lr=2e-5` epoch 8; checkpoint run awal tidak tersedia.

### Phase 2 — Asistensi Checkpoint 3

- [x] T003 [Plan:2.1] Siapkan `docs/checkpoint-3-indobert-assistance.md` berisi tabel eksperimen, plot, diagnosis, alasan pemilihan checkpoint, threshold final, dan batasan hasil test historis.
- [ ] T004 [Plan:2.2] Setelah asistensi benar-benar berlangsung, catat tanggal, peserta, masukan, keputusan, dan tindak lanjut di `docs/implementation-plan-minggu-13.md` serta laporan EAS.

### Phase 3 — Sinkronisasi laporan dan verifikasi

- [x] T005 [Plan:3.1] Sinkronkan angka run ulang, threshold final, plot, checkpoint, runtime/resource, batasan test, dan status asistensi di `EAS_Laporan_Proyek_ML_LMOP.md`, `docs/bab6-tuning-and-dl-design.md`, `docs/implementation-plan-minggu-13.md`, dan `docs/checkpoint-3-indobert-assistance.md`.
- [x] T006 [Plan:3.2] Validasi artefak, pastikan test tidak dipakai untuk tuning threshold, catat provenance checkpoint run ulang, dan jalankan `git diff --check`.
- [x] T007 [Plan:4.1–4.2] Jalankan evaluasi test deskriptif satu kali pada 6 Desember 2026 memakai `models/indobert_10epoch_retrain.pt` dan `--batch-size 8`; verifikasi `device: cuda`, 1.952 sampel, hash `3f5fad44...047fc0`, flag threshold, kedua operating point, lalu simpan ke `results/indobert_10epoch_retrain_test_metrics.json`.

## Urutan dan Dependensi

| Task | Bergantung pada | Selesai bila |
|---|---|---|
| T001 | JSON run awal dan run ulang | Plot loss dan metrik tersimpan serta sesuai riwayat JSON. |
| T002 | Checkpoint final run ulang dan data validation | Threshold beserta metrik operating point berasal hanya dari validation. |
| T003 | T001 dan hasil threshold | Paket bahan asistensi siap dibahas dengan keterbatasan yang dinyatakan jelas. |
| T004 | T003 dan asistensi yang benar-benar terlaksana | Catatan aktual asistensi tersedia; status tidak lagi berupa rencana. |
| T005 | T001, T002, dan status T004 | Empat dokumen konsisten dan seluruh artefak terhubung. |
| T006 | T005 | Pemeriksaan fakta dan kebersihan diff lulus. |
| T007 | T002 dan T005 | JSON hasil dibuat satu kali, metadata/hash/jumlah sampel/flag sesuai, dan kedua operating point lengkap. |

## Requirement Mapping

| REQ ID | Deskripsi | Plan Items | Bukti penyelesaian |
|---|---|---|---|
| REQ-001 | Menghasilkan plot loss dan metrik per epoch dari run awal dan run ulang untuk kandidat yang relevan. | 1.1, 3.1, 3.2 | `fig10`/`fig11` untuk run awal dan `fig12`/`fig13` untuk run ulang. |
| REQ-002 | Memilih operating threshold dari validation dengan Precision HS minimal 0.85 dan recall setinggi mungkin. | 1.2, 3.1, 3.2 | `results/indobert_10epoch_threshold_validation.json`; threshold `0,00184268`, P `0,8509`, R `0,8519`, `target_met: true`, `test_set_used: false`. |
| REQ-003 | Menjalankan dan mendokumentasikan asistensi Checkpoint 3 berdasarkan hasil terkini. | 2.1, 2.2, 3.1 | Bahan asistensi tersedia; catatan tanggal/peserta/masukan masih pending. |
| REQ-004 | Menyelaraskan Bab 6.5 dan dokumen terkait dengan artefak terbaru, sambil menjaga integritas interpretasi test historis. | 3.1, 3.2 | Laporan, Bab 6, checklist Minggu 13, dan bahan asistensi konsisten; test 4 epoch tetap historis. |
| REQ-005 | Menjalankan evaluasi test deskriptif satu kali untuk checkpoint run ulang setelah checkpoint/threshold dibekukan, lalu memverifikasi metadata dan metriknya. | 4.1, 4.2 | `results/indobert_10epoch_retrain_test_metrics.json`; `device: cuda`, 1.952 sampel, hash `3f5fad44...047fc0`, dua operating point lengkap, caveat test tercatat. |

## Catatan Provenance dan Batasan

- Checkpoint run awal 10 epoch tidak tersedia; `models/indobert.pt` berasal dari run ulang, bukan salinan checkpoint run awal. Run ulang memakai konfigurasi dan seed yang sama, tetapi hasilnya tidak identik karena perbedaan environment dan nondeterminisme GPU.
- `models/indobert_best.pt` adalah checkpoint historis 4 epoch (`lr=3e-5`) dan tidak dipakai sebagai model final 10 epoch.
- Threshold final dipilih hanya dari validation. Setelah threshold dibekukan, checkpoint run ulang dievaluasi satu kali secara deskriptif pada test set yang sama dengan run historis 4 epoch (6 Desember 2026); hasil ini bukan holdout independen, dan metrik test komparatif di laporan tetap hasil historis 4 epoch.
- Asistensi Checkpoint 3 belum terlaksana. Jangan mengisi tanggal, peserta, umpan balik, atau bukti sebelum ada konfirmasi aktual.
