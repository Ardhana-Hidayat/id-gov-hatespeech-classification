# Verifikasi Demo Streamlit — 8 Desember 2026

Checklist dari `implementation-plan-demo-streamlit.md` §5.

| Item | Status | Bukti |
| :--- | :---: | :--- |
| Demo berjalan dari root tanpa error | ✅ | `.\.venv\Scripts\python.exe -m streamlit run app.py` (Streamlit 1.68.0, Python 3.14.7, `.venv`), HTTP 200 di `localhost:8501`. |
| Tiga chip menghasilkan label sesuai smoke test | ✅ | `Netral` → Non-Hate Speech; `Kritik kebijakan` → Non-Hate Speech; `Kebencian` → Hate Speech (AppTest). |
| Slider threshold mengubah badge tanpa inferensi ulang | ✅ | Teks dengan P(HS)=0,1840: threshold 0,10 → Hate Speech; threshold 0,30 → Non-Hate Speech. Probabilitas tidak berubah. |
| Teks kosong / hanya simbol tidak crash | ✅ | Tombol nonaktif untuk teks kosong; teks `!!! ??? ...` menampilkan notice netral setelah cleaning kosong. |
| Satu layar di 1366×768 | ✅ | Screenshot `docs/figures/fig14_demo_streamlit.png`; `scrollWidth == innerWidth`, `scrollHeight == innerHeight` di 1366×768. |
| Panel menumpuk di lebar HP | ✅ | Diuji pada 390×844; tidak ada horizontal overflow. |
| Warna sesuai token | ✅ | Background `#fafafa`, surface `#ffffff`, border `#e4e4e7`, teks `#18181b`/`#71717a`, aksen `#18181b`; warna jenuh hanya badge HS/non-HS. |
| Angka strip metrik cocok JSON | ✅ | Val Macro F1 0,8736; Test @0,50 Macro F1 0,8703; Precision HS 0,8737. |

## Catatan lingkungan

- Plan menyebut `.venv` Python 3.15 alpha dengan pip rusak. Kondisi aktual: `.venv`
  berisi **Python 3.14.7** dan pip berfungsi; Streamlit dipasang di sana.
- `py -3.14` global belum memiliki `torch`/`transformers`/`streamlit`, sehingga
  perintah `py -3.14 -m streamlit run app.py` tidak dipakai. Gunakan:
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app.py
  # atau
  .\run_demo.ps1
  ```
- Checkpoint: `models/indobert_10epoch_retrain.pt`
  (SHA-256 `3f5fad44794c93e1fff461493cf0b88c2d9138e8e6c39858b8dfb7f095047fc0`).
