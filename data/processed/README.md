# data/processed

File `train.csv`, `val.csv`, dan `test.csv` **tidak di-commit** karena berisi
teks dataset dan ukurannya relatif besar. Hasilkan ulang dengan menjalankan
`notebooks/02_data_preparation.ipynb` setelah mengunduh data mentah:

```powershell
python src/download_data.py
```

`split_manifest.json` sengaja di-commit karena hanya berisi metadata:
seed, jumlah baris per split, dan hash teks test. File ini dipakai oleh
`src/check_data_preparation.py` untuk memverifikasi bahwa test set tidak
berubah dan tidak ada teks yang bocor antar-split.

Verifikasi:

```powershell
python src/check_data_preparation.py
```
