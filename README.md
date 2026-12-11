# Ruang Cerdas 5 Volt — Klasifikasi Tingkat Bukaan Pintu Kotak (Tim 11)

Capstone Deep Learning, Program Studi Sains Data ITERA, 2026/27 Ganjil.

## Kasus
Mengklasifikasi empat tingkat bukaan pintu kotak (penuh, setengah, sedikit, tutup) dari citra kamera web. Data direkam tim sendiri pada sesi 17 November 2026: 256 kondisi dari empat partisipan, kamera 1 gambar per detik. Sprint 2 memakai data Sprint 1 apa adanya, tanpa pengambilan data ulang.

## Jalur model
| Jalur | Anggota |
|---|---|
| CNN dari nol | Nydia Manda Putri |
| Autoencoder | Reynaldi Rahmad |
| Transfer Learning | Renisha Putri Giani |
| Transformer | Vania Claresta |
| Baseline HOG + Random Forest | tim |

## Temuan Sprint 2
- Setelah label diselaraskan ke jendela 9,5–12,5 detik, F1-makro CNN naik dari 0,195 ± 0,07 menjadi 0,665 ± 0,10 (3 seed, validasi).
- Augmentasi belum terbukti membantu. Validasi silang per partisipan (P01–P03) memberi F1-makro rata-rata 0,539 ± 0,07.
- Jalur lain belum semuanya dijalankan pada penyelarasan dan validasi yang sama, jadi belum ada peringkat antarjalur.

## Purwarupa B-min — Inferensi ONNX

Model Transformer berhasil diekspor ke format ONNX menggunakan checkpoint seed 3. Pengujian inferensi dilakukan menggunakan ONNX Runtime dengan CPUExecutionProvider pada 57 data validasi.

| Pengukuran | Hasil |
|---|---:|
| Format artefak | ONNX |
| Ukuran model | 559,11 KB |
| Latensi rata-rata | 1,392 ms/gambar |
| Latensi median | 1,203 ms/gambar |
| Latensi maksimum | 5,391 ms |
| Jumlah data validasi | 57 |

### Contoh inferensi

Berikut lima contoh prediksi model pada data validasi.

| Data | Label sebenarnya | Prediksi | Hasil |
|---|---|---|---|
| 1 | Buka penuh | Buka penuh | Benar |
| 2 | Buka penuh | Buka penuh | Benar |
| 3 | Buka penuh | Buka penuh | Benar |
| 4 | Buka setengah | Buka setengah | Benar |
| 5 | Buka setengah | Buka setengah | Benar |

Pengukuran ini menunjukkan bahwa model Transformer telah berhasil dijalankan melalui ONNX Runtime pada CPU. Hasil latensi tersebut belum dibandingkan langsung dengan CNN karena prosedur pengukurannya berbeda. Hasil ini juga belum menjadi dasar penetapan Transformer sebagai model dengan akurasi terbaik karena evaluasi tiga seed pada protokol yang sama belum tersedia.

## Batas
Validasi berasal dari partisipan yang sama dengan data latih. Data uji (P04) belum dievaluasi. Kamera hanya 1 gambar per detik, sehingga sekitar 2 bingkai per kondisi.

## Laporan dan hasil
- Laporan tim: [reports/tim.md](reports/tim.md)
- Laporan perorangan: folder `reports/individu/`
- Hasil per jalur: folder `results/`
- Catatan CNN: [models/123450018/catatan.md](models/123450018/catatan.md)

---

## Petunjuk template

### Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

### Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

### Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

### Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

### Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

### Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
