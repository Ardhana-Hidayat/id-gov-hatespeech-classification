## MINGGU 13 — [M → O] TUNING ADVANCED & DESAIN DEEP LEARNING

**Tujuan:** Model advanced teroptimasi dan model deep learning sudah berjalan end-to-end.

**Tugas:**
1. **Tuning Model 2:** Grid Search / Random Search dengan cross-validation; catat search space, best parameters, dan skor sebelum vs sesudah tuning (Bab 6.2.4).
2. Tulis kontrol overfitting pada model advanced (Bab 6.2.5).
3. Commit notebook `04_tuning_baseline_ml`. 
4. Commit notebook `04_tuning_advanced_ml`.
5. **Desain Model 3 (DL):** gunakan *fine-tuning* IndoBERT (`indobenchmark/indobert-base-p1`) dan jelaskan alasan pemilihan (Bab 6.5.1).
6. Dokumentasikan arsitektur, *inductive bias*, dan jumlah parameter model (Bab 6.5.2).
7. Siapkan tokenisasi khusus DL: `input_ids`, `attention_mask`, padding, dan truncation (Bab 6.5.3).
8. Jalankan fine-tuning, pilih checkpoint berdasarkan Macro F1 validation, dan laporkan metrik pada validation set (Bab 6.5.4–6.5.5).
7. Simpan notebook fine-tuning IndoBERT `05_tuning_indobert_dl.ipynb` beserta metrik validation.

**Deliverable:**
- Model 2 hasil tuning
- Model 3 berjalan end-to-end (training awal, belum final)

**Checklist selesai:**
- [x] Tuning memakai validation/CV, bukan test set
- [x] Arsitektur DL memenuhi syarat minimum (MLP ≥2 hidden layers, CNN ≥2 conv layers, RNN ≥1 layer, dst.)
- [x] Training awal berjalan tanpa error dan loss menurun
- [x] `model.summary()` tersimpan