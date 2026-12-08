# results/

Artefak metrik dan prediksi. Angka utama laporan ada di
`final_test_metrics_summary.csv`; angka run ulang 10 epoch **tidak** digabung
ke tabel itu dan dilaporkan terpisah di Bab 7.2.3.1.

| File | Isi | Sumber |
| :--- | :--- | :--- |
| `final_test_metrics_summary.csv` | Tabel perbandingan tiga model pada test historis 4 epoch | `src/build_final_report_artifacts.py` |
| `final_test_timings.csv` | Training dan inference time untuk tabel 7.3 | `src/evaluate_classical_test.py`, `src/measure_indobert_inference.py` |
| `final_test_metrics_classical.json` | Metrik validation/test baseline & advanced, waktu training/inference | `src/evaluate_classical_test.py` |
| `final_test_metrics_indobert.json` | Metrik validation/test checkpoint historis 4 epoch + threshold scan | `src/evaluate_indobert_test.py` |
| `indobert_10epoch_retrain_test_metrics.json` | Evaluasi deskriptif checkpoint run ulang 10 epoch pada test yang sama | `src/evaluate_indobert_final_test.py` |
| `indobert_10epoch_threshold_validation.json` | Grid threshold validation dan threshold final 0,00184268 | `src/evaluate_indobert_validation.py` |
| `indobert_inference_benchmark.json` | Benchmark inference GPU/CPU 1.952 baris | `src/measure_indobert_inference.py` |
| `dl_indobert_10epoch_retrain_val_metrics.json` | Riwayat training/validation run ulang 10 epoch | `src/train_indobert_10epoch_retrain.py` |
| `dl_indobert_10epoch_val_metrics.json` | Riwayat dua kandidat 10 epoch (run awal) | Notebook 05 / Colab |
| `subgroup_audit_test.csv` | Audit `is_gov` pada prediksi test historis | `src/subgroup_audit.py` |
| `baseline_test_predictions.csv`, `advanced_test_predictions.csv`, `indobert_test_predictions.csv` | Probabilitas dan prediksi per sampel | Script evaluasi |

Catatan:

- `metrics_summary.csv` adalah rekap **validation**, bukan test final.
- `final_test_metrics_summary.csv` memakai checkpoint IndoBERT **historis 4
  epoch**; ini dasar perbandingan Bab 7.3.
- Test set tidak dipakai untuk training/tuning, tetapi telah dievaluasi dua
  kali (4 epoch dan 10 epoch deskriptif). Lihat caveat di laporan.
- File `.pt` (checkpoint) tidak di-commit; simpan di `models/`.
