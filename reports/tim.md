# Laporan tim — Tim 11

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Kami membandingkan lima jalur model (CNN, Autoencoder, Transfer Learning, Transformer, dan baseline HOG + Random Forest) untuk mengklasifikasi empat tingkat bukaan pintu kotak dari citra kamera web. Temuan utama Sprint 2: setelah koreksi label (jendela 9,5–12,5 detik), F1-makro CNN naik dari 0,195 ± 0,07 menjadi 0,665 ± 0,10 pada validasi, tetapi jalur lain belum semuanya dijalankan di protokol yang sama, sehingga belum ada peringkat antarjalur.

## Protokol
- **Data:** sesi `sesi-20261117-174412`, 256 kondisi (empat partisipan, P01–P04), citra dari kamera web (1 gambar per detik) dan label dari rancangan kondisi meja. Tidak ada pengambilan data ulang di Sprint 2. `data_hash` MANIFEST: `b87eda5a3a7d5da25ecc14b3a603dfbd`.
- **Split beku (seed 2026):** P04 sebagai data uji dan tidak disentuh di Sprint 2 (`--final` tidak dijalankan; evaluasi sekali oleh Penjaga Data). Validasi diambil dari 10% kondisi P01–P03, sisanya data latih.
- **Penyelarasan label:** *sebelum* memakai bingkai dari 1 detik setelah kondisi mulai sampai kondisi selesai. *Sesudah* memakai jendela 9,5–12,5 detik dari awal kondisi, sesuai catatan pembimbing (pintu kondisi terlihat sekitar 10 detik kemudian). Pada penyelarasan sesudah, validasi 57 bingkai dan latih 518; pada sebelum, validasi 37 dan latih 348.
- **Masukan:** kotak dipotong dari bingkai (ROI) lalu diubah ke 224×224.
- **Metrik:** F1-makro (utama), F1 per bukaan, akurasi, dan galat tingkat (rata-rata selisih urutan kelas penuh, setengah, sedikit, tutup).
- **Seed 1–3** untuk konfigurasi akhir. Rerata ± simpangan baku sampel (n-1).
- **Bukti uji geser:** `models/123450018/uji_lonjakan.py` tidak menemukan lonjakan perubahan gambar yang jelas pada kondisi yang pintunya berubah, jadi geser tidak dipilih dari data ataupun dari F1 model. Koreksi sesudah adalah keputusan protokol tim.

## Hasil
Seluruh angka di bawah adalah validasi (bukan data uji). Kolom penyelarasan dan n_val wajib dibaca bersama F1, karena tidak semua baris dijalankan pada validasi yang sama.

| Jalur | NIM | Penyelarasan | n_val | F1-makro (3 seed) | Durasi per run | Parameter | Latensi |
|---|---|---|---|---|---|---|---|
| CNN | 123450018 | sesudah | 57 bingkai | 0,665 ± 0,10 | ±41 detik | 98.196 | 3,3 ms |
| Autoencoder | 122450088 | sesudah, satu bingkai akhir per kondisi | 19 kondisi | 0,726 ± 0,045 | [] | [] | [] |
| Transfer Learning | 122450079 | sebelum | 37 bingkai | 0,271 ± 0,043 | ±810 detik | [] | [] |
| Transformer | 123450029 | sebelum, satu bingkai akhir per kondisi | 19 kondisi | 0,236 ± 0,111 | ±80 detik | [] | [] |
| Baseline HOG + Random Forest | baseline | sebelum | 37 bingkai | 0,260 ± 0,023 | ±12 detik | tidak berlaku | [] |

CNN, hasil akhir 3 seed: akurasi 0,678 ± 0,10 dan galat tingkat 0,43 ± 0,11. Pada validasi silang per partisipan (P01, P02, P03 sebagai validasi bergantian, seed 1) F1-makro CNN rerata 0,539 ± 0,07. Latensi CNN diukur pada CPU laptop, median 200 kali, satu citra per kali, hanya lewatan model tanpa praproses.

F1 per bukaan CNN (seed 1, validasi 57 bingkai): penuh 0,63; setengah 0,77; sedikit 0,81; tutup 0,74. Matriks kebingungan (baris kelas benar, kolom prediksi):

| | penuh | setengah | sedikit | tutup |
|---|---|---|---|---|
| penuh | 6 | 3 | 0 | 3 |
| setengah | 1 | 12 | 1 | 0 |
| sedikit | 0 | 2 | 15 | 2 |
| tutup | 0 | 0 | 2 | 10 |

**Ablation tiap jalur** (seed 1 kecuali disebut lain; sebelum vs sesudah koreksi diutamakan):

| Jalur | Ablation | Hasil F1-makro |
|---|---|---|
| CNN | sebelum vs sesudah koreksi (3 seed) | 0,195 ± 0,07 menjadi 0,665 ± 0,10 |
| CNN | tanpa vs dengan augmentasi (sesudah, 3 seed) | 0,665 ± 0,10 dan 0,708 ± 0,04 |
| Autoencoder | A0 (sebelum) vs A1 (sesudah) | 0,221 (n_val 37) menjadi 0,457 (n_val 57) |
| Autoencoder | seluruh bingkai vs satu bingkai akhir (sesudah) | 0,457 (57 bingkai) dan 0,726 (19 kondisi) |
| Transfer Learning | backbone beku vs buka layer4 | 0,252 dan 0,289 |
| Transfer Learning | tanpa vs dengan weight decay (buka layer4) | 0,289 dan 0,183 |
| Transformer | tanpa vs dengan augmentasi | 0,249 dan 0,198 |
| Transformer | seluruh bingkai vs satu bingkai akhir | 0,249 (37 bingkai) dan 0,365 (19 kondisi) |
| Baseline HOG | tanpa vs dengan class weight | 0,279 dan 0,221 |

**Analisis kesalahan (CNN, validasi 57 bingkai, seed 1):** kesalahan terbanyak ada pada tingkat yang berdekatan (setengah dan sedikit). Pada seed 3, kelas sedikit banyak ditebak setengah (14 dari 19). Pada ketiga seed, kelas penuh salah ke tutup pada 3 dari 12 kondisi. Pada validasi silang, kelas tutup tidak pernah diprediksi pada partisipan P03 (0 dari 48).

**Hasil tambahan purwarupa B-min (Transformer):**

Model Transformer diekspor ke format ONNX menggunakan checkpoint seed 3. Hasil ekspor menghasilkan artefak berukuran 559,11 KB. Pengukuran menggunakan ONNX Runtime dengan CPUExecutionProvider pada 57 data validasi menghasilkan latensi rata-rata 1,392 ms per gambar, median 1,203 ms, dan maksimum 5,391 ms.

Lima contoh inferensi dari data validasi:

| Data | Label sebenarnya | Prediksi |
|---|---|---|
| 1 | Buka penuh | Buka penuh |
| 2 | Buka penuh | Buka penuh |
| 3 | Buka penuh | Buka penuh |
| 4 | Buka setengah | Buka setengah |
| 5 | Buka setengah | Buka setengah |

**Pembaruan purwarupa B-min Sprint 2:**

Sebagai hasil pekerjaan integrasi, model Transformer juga telah berhasil diekspor ke ONNX dengan ukuran 559,11 KB dan latensi rata-rata 1,392 ms per citra pada CPU. Hasil ini menjadi bukti implementasi jalur inferensi B-min. Pengukuran tersebut belum menjadi perbandingan latensi langsung dengan CNN karena prosedur pengukuran kedua model berbeda. Keputusan rekomendasi akhir tetap perlu mempertimbangkan kesepakatan tim dan hasil evaluasi pada protokol yang sama.

## Analisis
**Fakta eksperimen.**
- Koreksi label menaikkan F1-makro pada dua jalur yang sudah menjalankannya: CNN (0,195 menjadi 0,665, tiga seed) dan Autoencoder (0,221 menjadi 0,457, seed 1). Arahnya sama, tetapi jumlah bingkai validasi ikut berubah (37 menjadi 57), jadi selisihnya bukan perbandingan pada validasi yang identik.
- Augmentasi tidak menunjukkan keuntungan yang jelas: pada CNN rerata naik tetapi arahnya berbeda antar seed (seed 1 turun, seed 3 naik), dan pada Transformer menurun.
- Antarseed bervariasi besar (misalnya CNN 0,553 sampai 0,739; Transformer 0,170 sampai 0,365).
- Pada TL, membuka layer4 dan weight decay saling berinteraksi (F1 0,289 tanpa weight decay dan 0,183 dengan).

**Interpretasi.**
- Naiknya F1 setelah koreksi konsisten dengan label sebelumnya tidak sejajar dengan saat pintu benar-benar terlihat.
- Perbedaan antarjalur belum dapat dibaca sebagai perbedaan kapasitas model, karena TL dan Transformer masih pada penyelarasan sebelum, dan Autoencoder dan Transformer dihitung pada 19 kondisi.

**Dugaan (belum diuji).**
- Tertukarnya tingkat berdekatan dan salahnya penuh ke tutup diduga berasal dari plafon label: pintu masih bergerak di dalam jendela waktu, dan catatan sesi mencatat 7 dari 8 sampel kondisi tutup yang diperiksa tampak terbuka.
- Efek perbedaan pegangan kotak antar-orang pada hasil belum dapat dipisahkan, karena augmentasi geser dan skala belum terbukti membantu.

## Rekomendasi
Untuk anggaran komputasi ini (CPU laptop, ≤ 20 menit per run), **CNN diusulkan sebagai jalur B-min sementara**, dengan alasan: F1-makro 0,665 ± 0,10 pada tiga seed di penyelarasan sesudah, durasi sekitar 41 detik per run, dan hasilnya sudah dicek dengan validasi silang per partisipan (rerata F1-makro 0,539). Autoencoder tercatat lebih tinggi (0,726), tetapi dihitung pada 19 kondisi saja sehingga belum sebanding dengan CNN. Keputusan akhir menunggu jalur lain dijalankan ulang pada penyelarasan dan validasi yang sama. Ukuran model CNN 98.196 parameter (sekitar 0,39 MB) dan latensi median 3,3 ms per citra pada CPU laptop (hanya lewatan model, tanpa praproses).

Batas berlaku:
- Validasi berasal dari partisipan yang sama dengan data latih (P01–P03), jadi bisa lebih optimistis daripada partisipan baru. Data uji P04 belum dievaluasi.
- Kamera hanya 1 gambar per detik, sehingga sekitar 2 bingkai per kondisi.
- Wajah partisipan sebagian terlihat di bingkai; tidak ditampilkan di laporan ini.
- Catatan sesi menemukan banyak kondisi tutup yang tampak terbuka dan tangan terlihat di bingkai (pemeriksaan mutu visual belum lolos).

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Nydia Manda Putri | 123450018 | CNN | Koordinator | Ringkasan, Protokol, Rekomendasi, dan hasil CNN |
| Reynaldi Rahmad | 122450088 | Autoencoder | Integrasi dan pengukuran purwarupa B-min Transformer ONNX  |Hasil pengukuran B-min dan dokumentasi inferensi|
| Renisha Putri Giani | 122450079 | Transfer Learning | [] | [] |
| Vania Claresta | 123450029 | Transformer | [] | [] |

Komponen yang tidak tersedia (bila ada): hasil Transfer Learning (Renisha Putri Giani) dan Transformer (Vania Claresta) pada penyelarasan sesudah belum tersedia. Dampaknya, tidak ada perbandingan antarjalur pada validasi yang sama.
