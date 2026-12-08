# Implementation Plan — Demo Streamlit Klasifikasi Ujaran Kebencian

**Konteks:** `app.py` di root proyek sudah berfungsi (checkpoint
`models/indobert_10epoch_retrain.pt`, preprocessing identik notebook 02,
threshold default 0,50, smoke test lolos 7 Des 2026). Plan ini adalah
tahap berikutnya: menata ulang UI-nya mengikuti gaya platform
**Konverter Markdown** — minimalis, clean, satu layar, tanpa dekorasi
berlebih — tanpa mengubah logika model sama sekali.

**Prinsip yang dijaga:**

1. Logika inferensi tidak disentuh. Yang berubah hanya presentasi.
2. Satu aksen warna saja (hitam shadcn). Warna semantik hanya muncul
   pada status hasil (HS / non-HS), itu pun versi lembutnya.
3. Demo harus tetap jujur: angka model yang ditampilkan adalah angka
   terverifikasi (@0,50), disclaimer human-in-the-loop tetap ada.

---

## 1. Token desain (dari Konverter Markdown)

| Token | Nilai | Pemakaian |
|---|---|---|
| Background halaman | `#fafafa` (zinc-50) | latar utama |
| Surface / kartu | `#ffffff` | panel input, panel hasil, kartu metrik |
| Border | `#e4e4e7` (zinc-200), 1px | semua kartu & input |
| Teks utama | `#18181b` (zinc-900) | judul, isi |
| Teks sekunder | `#71717a` (zinc-500) | caption, label, footer |
| Aksen (satu-satunya) | `#18181b` | tombol primer, slider, fokus input |
| Radius | 12px kartu, 8px input/tombol | konsisten di semua elemen |
| Shadow | sangat tipis / tanpa | `0 1px 2px rgba(0,0,0,.04)` maksimum |
| Font | Plus Jakarta Sans | seluruh UI; fallback `system-ui` |
| Status HS | latar `#fef2f2`, teks `#991b1b`, border `#fecaca` | hanya badge hasil |
| Status non-HS | latar `#f0fdf4`, teks `#166534`, border `#bbf7d0` | hanya badge hasil |

Aturan turunan: tidak ada gradien, tidak ada ikon dekoratif besar,
tidak ada warna brand lain. Hierarki dibangun dari ukuran font dan
ruang kosong, bukan dari warna.

## 2. Pemetaan ke Streamlit

Streamlit tidak punya design system bebas; gaya dicapai lewat dua lapis:

### 2.1 Tema resmi — `.streamlit/config.toml`

```toml
[theme]
base = "light"
primaryColor = "#18181b"
backgroundColor = "#fafafa"
secondaryBackgroundColor = "#ffffff"
textColor = "#18181b"
font = "sans serif"

[server]
headless = true
```

Ini mengendalikan warna dasar widget (slider, tombol, fokus) agar
selaras sebelum CSS kustom masuk.

### 2.2 CSS kustom — satu blok `st.markdown(..., unsafe_allow_html=True)`

Isi blok CSS (ditaruh di fungsi `inject_style()` di `app.py`):

- Import Plus Jakarta Sans dari Google Fonts, terapkan ke
  `html, body, [class*="css"]`.
- Sembunyikan chrome Streamlit: `#MainMenu`, `footer`, header bawaan
  (`[data-testid="stHeader"]` dibuat transparan).
- Lebar konten dibatasi: `.block-container { max-width: 1080px;
  padding-top: 2.5rem; }` — meniru rasa "satu layar terpusat"
  Konverter Markdown.
- Kartu: class `.card` (putih, border zinc-200, radius 12px,
  padding 20–24px) dipakai membungkus panel input dan panel hasil
  lewat `st.container(border=True)` + override border/radius-nya,
  atau div manual bila perlu kontrol penuh.
- Textarea: border zinc-200, radius 8px, fokus ring hitam tipis
  (`box-shadow: 0 0 0 1px #18181b`), tanpa glow biru bawaan.
- Tombol primer: latar `#18181b`, teks putih, radius 8px, hover
  `#27272a`; tombol sekunder (chip contoh): putih, border zinc-200,
  teks zinc-700, hover latar `#f4f4f5`.
- Slider: rel zinc-200, thumb & isian hitam (mengikuti primaryColor).
- Progress bar probabilitas: trek `#f4f4f5`, isian `#18181b`
  (bukan hijau/merah — warna status cukup di badge).
- Badge hasil: pill kecil radius 999px memakai token status di atas.

Catatan jujur soal kerapuhan: selector `data-testid` Streamlit bisa
berubah antar versi mayor. Mitigasi: pin versi di `requirements.txt`
(`streamlit>=1.37,<2`) dan kumpulkan semua override di satu fungsi
`inject_style()` agar mudah diperbaiki di satu tempat.

## 3. Layout target

Meniru pola dua panel Konverter Markdown (input | output):

```
┌────────────────────────────────────────────────────────┐
│  Klasifikasi Ujaran Kebencian                          │  judul 28px semibold
│  IndoBERT · human-in-the-loop, bukan penghapus otomatis│  caption zinc-500
├──────────────────────────┬─────────────────────────────┤
│  INPUT                   │  HASIL                      │
│  [chip contoh ×3]        │  badge status               │
│  ┌────────────────────┐  │  probabilitas HS 0,0000     │
│  │ textarea           │  │  ▓▓▓░░░░░░░ bar             │
│  └────────────────────┘  │  threshold 0,50 (slider)    │
│  [ Klasifikasi ]         │  ▸ teks setelah preprocessing│
├──────────────────────────┴─────────────────────────────┤
│  Model: IndoBERT retrain 10 epoch lr 2e-5 epoch 8 ·    │  strip metrik
│  Val Macro F1 0,8736 · Test @0,50 Macro F1 0,8703 ·    │  teks kecil zinc-500
│  Precision HS 0,8737                                   │
└────────────────────────────────────────────────────────┘
```

Keputusan layout:

- **Tanpa sidebar.** Sidebar bawaan Streamlit terasa "dashboard";
  Konverter Markdown satu layar tanpa panel samping. Info model pindah
  ke strip metrik di bawah (satu baris teks kecil), slider threshold
  pindah ke panel hasil karena ia bagian dari keputusan, bukan setting
  tersembunyi.
- Dua kolom `st.columns([1, 1], gap="large")`; di layar sempit
  Streamlit menumpuknya otomatis — urutan input dulu, hasil sesudahnya
  tetap masuk akal.
- Contoh teks jadi **chip tombol** kecil di atas textarea (bukan
  selectbox), meniru pola aksi cepat di converter. Klik chip mengisi
  textarea lewat `st.session_state`.
- State kosong panel hasil: teks zinc-500 "Hasil klasifikasi akan
  muncul di sini." — bukan kotak kosong membingungkan.

## 4. Langkah implementasi

1. **Tema dasar** — buat `.streamlit/config.toml` sesuai §2.1;
   pin `streamlit>=1.37,<2` di `requirements.txt`.
2. **Fungsi `inject_style()`** — blok CSS §2.2; panggil sekali di
   awal `main()` setelah `set_page_config(layout="wide")` (lebar
   dibatasi CSS, bukan mode centered bawaan yang terlalu sempit
   untuk dua panel).
3. **Struktur ulang `main()`** — header (judul + caption), dua kolom
   input/hasil, strip metrik, footer disclaimer. Hapus sidebar.
4. **Chip contoh** — tiga tombol sekunder; state textarea di
   `st.session_state["text"]`; contoh yang dipakai adalah yang sudah
   terverifikasi klasifikasinya pada smoke test 7 Des.
5. **Panel hasil** — badge status (HTML pill), angka probabilitas
   4 desimal, progress bar, slider threshold 0,05–0,95 default 0,50,
   expander "teks setelah preprocessing" (tetap ada: transparansi
   preprocessing adalah nilai jual metodologis demo ini).
6. **State & umpan balik** — `st.spinner` hanya saat model pertama
   kali dimuat (`@st.cache_resource` sudah ada); tombol nonaktif bila
   teks kosong; hasil lama tidak hilang saat slider digeser
   (simpan probabilitas terakhir di `session_state`, keputusan
   dihitung ulang dari threshold tanpa inferensi ulang).
7. **Verifikasi** — checklist §5, lalu commit bersama `app.py`.

## 5. Checklist verifikasi

- [ ] `py -3.14 -m streamlit run app.py` dari root proyek membuka
      demo tanpa error (ingat: `.venv` proyek Python 3.15 alpha,
      pip-nya rusak — jangan pakai untuk demo).
- [ ] Tiga contoh chip menghasilkan label sesuai smoke test
      (netral → non-HS, kritik kebijakan → non-HS, HS → HS).
- [ ] Menggeser threshold mengubah badge tanpa memuat ulang model.
- [ ] Teks kosong / hanya simbol: tombol nonaktif atau pesan jelas,
      tidak crash (cleaning bisa menghasilkan string kosong).
- [ ] Tampilan satu layar di 1366×768 tanpa scroll berarti;
      di lebar HP panel menumpuk rapi.
- [ ] Tidak ada warna di luar token §1; satu-satunya warna jenuh
      adalah badge status.
- [ ] Angka di strip metrik cocok dengan JSON hasil
      (Val 0,8736; Test @0,50 Macro 0,8703, Precision 0,8737).

## 6. Di luar cakupan plan ini

- Mengganti checkpoint atau threshold default (keputusan terpisah:
  operating point 0,50 vs hasil sweep validation 0,00184).
- Deploy publik (Streamlit Community Cloud dsb.) — checkpoint 475 MB
  dan ketergantungan kamus slang lokal membuat deploy perlu plan
  sendiri; demo ini untuk presentasi lokal.
- Batch classification / unggah CSV — tidak diminta rubrik,
  menambah permukaan kegagalan saat presentasi.

## 7. Risiko yang diketahui

- **Disk C: laptop nyaris penuh (0,04 GB bebas per 7 Des).** Cache
  Hugging Face harus diarahkan ke D: (`HF_HOME=D:\hf-cache`) atau
  ruang C: dibebaskan sebelum presentasi, kalau tidak pemuatan model
  bisa gagal di depan penguji.
- **Probabilitas jenuh.** Checkpoint epoch 8 mengeluarkan prob.
  mendekati 0/1; bar probabilitas akan terlihat "penuh/kosong"
  hampir selalu. Itu sifat modelnya, bukan bug UI — dan alasan
  angka 4 desimal tetap ditampilkan apa adanya.
- **CSS override rapuh** antar versi Streamlit — mitigasi pin versi
  + satu fungsi `inject_style()` (§2.2).
