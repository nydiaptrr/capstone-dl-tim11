# Tim 11 — Klasifikasi Tingkat Bukaan Pintu Kotak Menggunakan Citra

## Gambaran Umum Proyek

### Deskripsi proyek

Proyek ini mengembangkan dan membandingkan lima jalur pembelajaran mesin untuk mengklasifikasikan tingkat bukaan pintu kotak berdasarkan citra kamera web. Kasus yang dikaji terdiri atas empat kondisi, yaitu pintu terbuka penuh, terbuka setengah, terbuka sedikit, dan tertutup.

### Pertanyaan penelitian

1. Bagaimana kinerja CNN, Autoencoder, Transfer Learning, Transformer, dan HOG + Random Forest dalam mengklasifikasikan tingkat bukaan pintu?
2. Bagaimana pengaruh penyelarasan label, augmentasi, dan konfigurasi model terhadap F1-makro?
3. Jalur model mana yang paling sesuai untuk dijadikan purwarupa dengan keterbatasan komputasi CPU?

## Data Penelitian

Data yang digunakan merupakan data primer dari eksperimen meja Tim 11.

- **Sesi label:** `sesi-20261117-174412`
- **Sesi kamera:** `web-20261117-174402-0950`
- **Jumlah kondisi:** 256 kondisi.
- **Partisipan:** empat partisipan (P01–P04).
- **Kelas:** buka penuh, buka setengah, buka sedikit, dan tutup.
- **Sumber citra:** kamera web dengan frekuensi satu gambar per detik.
- **Ukuran masukan:** citra dipotong menggunakan ROI dan diubah menjadi 224 × 224 piksel.

Data tidak disimpan dalam repositori. Pengguna perlu menyiapkan data secara mandiri sesuai struktur dan petunjuk pada `data/MANIFEST.json`.

## Protokol Eksperimen

Pemisahan data menggunakan seed 2026 dengan ketentuan:

- P04 ditetapkan sebagai data uji dan tidak digunakan dalam eksperimen Sprint 2.
- Data validasi diambil sebesar 10% dari kondisi P01–P03.
- Sisanya digunakan sebagai data latih.
- Penyelarasan label menggunakan jendela 9,5–12,5 detik sejak awal kondisi.

Pada penyelarasan setelah koreksi, terdapat 518 bingkai latih dan 57 bingkai validasi. Beberapa eksperimen terdahulu masih menggunakan penyelarasan sebelum koreksi dengan 348 bingkai latih dan 37 bingkai validasi.

Metrik utama adalah F1-makro. Metrik tambahan meliputi akurasi, F1 per kelas, dan galat tingkat bukaan.

Setiap konfigurasi akhir dievaluasi menggunakan tiga seed. Hasil disajikan sebagai rerata dan simpangan baku sampel.

## Perbandingan Jalur Model

Hasil eksperimen pada data validasi:

| Jalur | Penyelarasan | F1-makro (3 seed) | Durasi |
|---|---|---:|---:|
| CNN | Sesudah | 0,665 ± 0,10 | ±41 detik |
| Autoencoder | Sesudah | 0,726 ± 0,045 | Belum tersedia |
| Transfer Learning | Sebelum | 0,271 ± 0,043 | ±810 detik |
| Transformer | Sebelum | 0,236 ± 0,111 | ±80 detik |
| HOG + Random Forest | Sebelum | 0,260 ± 0,023 | ±12 detik |

**Catatan:** Hasil tersebut belum dapat digunakan sebagai peringkat final antarmodel karena penyelarasan label dan jumlah data validasi belum seragam.

## Purwarupa B-min

CNN diusulkan sebagai jalur B-min sementara dengan pertimbangan kinerja, waktu komputasi, dan hasil validasi silang.

| Komponen | Hasil |
|---|---|
| Jalur model | CNN |
| Jumlah parameter | 98.196 |
| Ukuran model perkiraan | 0,39 MB (sekitar 390 KB) |
| Latensi inferensi | Median 3,3 ms per citra |
| Perangkat pengujian | CPU laptop |

Latensi diukur menggunakan 200 pengulangan untuk satu citra per pengujian, tanpa menghitung waktu praproses.

**Contoh keluaran inferensi:**

Masukan: citra pintu kotak.

Keluaran: salah satu dari empat kelas tingkat bukaan, yaitu buka penuh, buka setengah, buka sedikit, atau tutup.

Contoh tersebut menggambarkan format keluaran klasifikasi, bukan hasil pengujian inferensi tertentu.

## Batas Penerapan

1. Data validasi berasal dari partisipan yang sama dengan data latih sehingga hasilnya belum menggambarkan kemampuan generalisasi terhadap partisipan baru.
2. Data uji P04 belum dievaluasi.
3. Kamera hanya mengambil satu gambar per detik.
4. Terdapat kondisi pintu tertutup yang secara visual masih tampak terbuka.
5. Pemeriksaan mutu visual data belum sepenuhnya lolos.
6. Perbandingan antarmodel belum sepenuhnya setara karena perbedaan penyelarasan label dan jumlah data validasi.

Dengan demikian, hasil penelitian ini masih terbatas pada kondisi eksperimen meja yang digunakan.

## Anggota Tim

| Nama | NIM | Jalur |
|---|---|---|
| Nydia Manda Putri | 123450018 | CNN |
| Reynaldi Rahmad | 122450088 | Autoencoder |
| Renisha Putri Giani | 122450079 | Transfer Learning |
| Vania Claresta | 123450029 | Transformer |

## Dokumentasi

- [Laporan Tim](reports/tim.md)
- [AI Log](AI_LOG.md)

## Cara Menjalankan Ulang

### 1. Persiapan lingkungan

Buat virtual environment terlebih dahulu.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

Pasang dependensi:

```bash
pip install -r requirements.txt
pip install pytest
```

### 2. Persiapan data

Siapkan data satu kali menggunakan arsip eksperimen Tim 11:

- Sesi label: `sesi-20261117-174412`
- Sesi kamera: `web-20261117-174402-0950`

Ekstrak data ke folder `data/` sesuai struktur yang dijelaskan dalam `data/MANIFEST.json`.

Dataset tidak disertakan dalam repositori sehingga perlu disiapkan secara terpisah sebelum menjalankan eksperimen.

### 3. Pengujian

Jalankan pengujian otomatis untuk memeriksa fungsi-fungsi proyek:

```bash
python -m pytest -q
```

### 4. Menjalankan eksperimen

Jalankan seluruh jalur model menggunakan tiga seed:

```bash
python run_all.py --seeds 1 2 3
```

### 5. Memeriksa hasil

Hasil eksperimen dan evaluasi dapat diperiksa pada folder berikut:

- `results/`: menyimpan hasil eksperimen setiap model.
- `reports/hasil_komparasi.md`: menyimpan tabel perbandingan kinerja model berdasarkan tiga seed.

Seluruh model menggunakan data dan protokol evaluasi yang sama agar hasil perbandingan lebih konsisten dan dapat direproduksi.