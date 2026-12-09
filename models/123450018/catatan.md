# Catatan model 123450018

## Alasan optimizer
Saya memakai Adam dengan learning rate 1e-3. Dari Modul 03, SGD sangat bergantung pada learning rate, sedangkan Adam menyesuaikan besar langkah untuk tiap parameter dan bisa berjalan pada learning rate yang jauh lebih kecil. Jadi lebih mudah dipakai, apalagi waktu pelatihan kami terbatas (maksimal 20 menit per run di CPU). Pada Sprint 2 saya tidak membandingkannya dengan SGD atau Momentum, jadi Adam tetap dipakai sampai konfigurasi akhir.

## Regularisasi
Saya memakai Batch Normalization setelah tiap lapisan konvolusi dan Dropout 0,3 sebelum lapisan linear terakhir. Keduanya tidak diuji lepas satu per satu pada Sprint 2, karena ablation yang dipilih adalah koreksi label (sebelum dan sesudah) dan augmentasi (lihat di bawah).

## Pencarian hyperparameter (tabel)
| Konfigurasi | lr | batch | dropout | epoch | catatan |
|---|---|---|---|---|---|
| awal (Sprint 1) | 1e-3 | 32 | 0,3 | 8 | seed 1: F1-makro 0,261, dijalankan di laptop teman satu tim |
| c0 | 1e-3 | 32 | 0,3 | 8 | dijalankan ulang di laptop saya, seed 1: F1-makro 0,274 |
| e30 | 1e-3 | 32 | 0,3 | 30 | seed 1: F1-makro 0,228 |

Ketiga baris di atas dijalankan dengan penyelarasan label sebelum koreksi. Hyperparameter c0 tidak diubah setelah koreksi.

## Ablation (>= 2)
Ablation 1 dan 2 memakai 3 seed pada data dan split Sprint 1 yang sama, dengan konfigurasi c0 (8 epoch, tanpa augmentasi) kecuali yang diubah. Metrik utamanya F1-makro. Galat tingkat adalah rata-rata selisih kelas, dengan urutan kelas penuh, setengah, sedikit, tutup. Nilai 0 berarti semua tebakan benar. Nilai ± adalah simpangan baku sampel (n-1).

**Ablation 1: sebelum vs sesudah koreksi label.** Diganti lewat TIM11_LABEL_ALIGNMENT di pemuat bersama (src/protokol/data.py). "Sebelum" memakai jendela detik 1 sampai akhir kondisi. "Sesudah" memakai jendela 9,5-12,5 detik sesuai protokol bersama dan catatan pembimbing. Saya tidak memilih koreksi ini dari F1 model.

| Varian | n_train | n_val | F1-makro | Akurasi | Galat tingkat |
|---|---|---|---|---|---|
| Sebelum | 348 | 37 | 0,195 ± 0,07 | 0,234 ± 0,03 | 1,24 ± 0,23 |
| Sesudah | 518 | 57 | 0,665 ± 0,10 | 0,678 ± 0,10 | 0,43 ± 0,11 |

**Ablation 2: augmentasi (setelah koreksi).** Geser, skala, dan kecerahan ringan.

| Varian | F1-makro | Akurasi | Galat tingkat |
|---|---|---|---|
| Tanpa augmentasi | 0,665 ± 0,10 | 0,678 ± 0,10 | 0,43 ± 0,11 |
| Dengan augmentasi | 0,708 ± 0,04 | 0,725 ± 0,04 | 0,39 ± 0,05 |

Per seed, F1-makro tanpa dan dengan augmentasi: seed 1 0,739 dan 0,663; seed 2 0,704 dan 0,722; seed 3 0,553 dan 0,739. Arahnya tidak sama di semua seed dan selisih rerata lebih kecil dari simpangan baku tanpa augmentasi, jadi augmentasi belum terbukti membantu. Augmentasi tidak dipilih untuk konfigurasi akhir.

Dua catatan untuk ablation 1. Pertama, ukuran data berubah (348/37 menjadi 518/57), jadi kedua varian tidak dinilai pada frame validasi yang sama. Kedua, kondisi validasi berasal dari partisipan yang sama dengan data latih.

**Ablation tambahan (penyelarasan sebelum, seed 1, n_val 37).** Dijalankan sebelum koreksi tersedia di main.

| Varian | Perubahan | Epoch | n_val | F1-makro | Akurasi | Galat tingkat | Kesimpulan |
|---|---|---|---|---|---|---|---|
| c0 | acuan: tanpa augmentasi, detik 1-3 | 8 | 37 | 0,274 | 0,270 | 1,00 | acuan |
| c1 | augmentasi geser, skala, dan kecerahan ringan | 8 | 37 | 0,115 | 0,135 | 1,22 | lebih rendah, loss latih hampir tidak turun |
| j1 | hanya detik 2-3 | 8 | 18 | 0,225 | 0,333 | 1,00 | data tinggal separuh (3 kondisi tanpa citra), tidak lebih baik |
| e30 | 30 epoch | 30 | 37 | 0,228 | 0,378 | 0,89 | loss latih turun ke 0,90, tetapi F1 validasi tidak naik |
| e30_aug | 30 epoch dan augmentasi | 30 | 37 | 0,263 | 0,324 | 1,41 | loss latih tetap sekitar 1,33 |

Pada penyelarasan sebelum, selisih antarvarian kecil dibanding ukuran validasi (37 frame, dan 18 untuk j1), jadi tidak ada varian yang dapat dikatakan lebih baik dari acuan.

Uji lonjakan (uji_lonjakan.py) tidak menemukan lonjakan perubahan gambar yang jelas pada kondisi yang pintunya berbeda dari kondisi sebelumnya. Satu-satunya petunjuk yang lemah ada di detik 2-3, dan itu yang mendasari j1. Karena itu geser label tidak saya pilih dari data saya sendiri. Koreksi "sesudah" berasal dari protokol tim, bukan dari F1 model.

## Validasi silang per partisipan
P04 tetap dipegang sebagai data uji, jadi lipatannya hanya tiga (P01, P02, P03), bukan empat. Setiap lipatan memakai seed 1.

| Konfigurasi | P01 | P02 | P03 | Rerata ± sb (F1-makro) |
|---|---|---|---|---|
| c0, sebelum (8 epoch) | 0,209 | 0,229 | 0,169 | 0,203 ± 0,03 |
| e30, sebelum (30 epoch) | 0,291 | 0,099 | 0,168 | 0,186 ± 0,10 |
| c0, sesudah (8 epoch) | 0,563 | 0,597 | 0,458 | 0,539 ± 0,07 |

Pada c0 sesudah, akurasi per lipatan 0,592, 0,599, dan 0,526, galat tingkat 0,64, 0,59, dan 0,63 (n_val 191-192 frame). Dua baris pertama di tabel di atas memakai penyelarasan sebelum dan sekitar 128 frame validasi, sedangkan baris ketiga memakai penyelarasan sesudah, jadi jumlah frame validasinya berbeda.

Pada penyelarasan sebelum, F1-makro pada partisipan yang belum pernah dilihat model berada di bawah tebakan acak (0,25), dan e30 tidak stabil (di lipatan P02 semua frame ditebak sebagai tutup). Pada penyelarasan sesudah, semua lipatan di atas 0,25, tetapi P03 paling rendah: kelas tutup tidak pernah terprediksi (0 dari 48) dan hampir semuanya ditebak sedikit.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir adalah c0 dengan penyelarasan sesudah: 8 epoch, tanpa augmentasi, geser 0. Saya memilihnya karena augmentasi tidak terbukti membantu, dan konfigurasi ini paling sederhana.

| Seed | Akurasi val | F1-makro val | Galat tingkat |
|---|---|---|---|
| 1 | 0,754 | 0,739 | 0,351 |
| 2 | 0,719 | 0,704 | 0,386 |
| 3 | 0,561 | 0,553 | 0,561 |
| Rerata ± sb | 0,678 ± 0,10 | 0,665 ± 0,10 | 0,433 ± 0,11 |

Matriks kebingungan seed 1 (baris kelas benar, kolom prediksi; urutan penuh, setengah, sedikit, tutup):

| | penuh | setengah | sedikit | tutup |
|---|---|---|---|---|
| penuh | 6 | 3 | 0 | 3 |
| setengah | 1 | 12 | 1 | 0 |
| sedikit | 0 | 2 | 15 | 2 |
| tutup | 0 | 0 | 2 | 10 |

Kesalahan terbanyak ada di tingkat yang berdekatan (setengah dan sedikit, terutama pada seed 3, ketika sedikit banyak ditebak setengah). Pada ketiga seed, penuh salah ke tutup 3 dari 12 kondisi. Penyebabnya belum diketahui, dugaan saya ada hubungannya dengan label.

Masukan model `[N, 3, 224, 224]`, keluaran 4 kelas. data_hash sama dengan MANIFEST tim (b87eda5a3a7d5da25ecc14b3a603dfbd). File metrics.json di repo berisi seed 3, yaitu run terakhir. Data uji (P04) tidak dievaluasi dan --final tidak dijalankan.

## Batas
- Validasi hanya 57 frame setelah koreksi (37 sebelum), dan kondisi validasinya berasal dari partisipan yang sama dengan data latih. Nilainya bisa lebih optimistis daripada pada partisipan baru. Antarseed hasilnya bervariasi cukup besar (F1-makro 0,553 sampai 0,739).
- Pada validasi silang per partisipan, F1-makro rata-rata 0,539, lebih rendah daripada pada validasi biasa. Kelas tutup tidak dikenali sama sekali pada P03.
- Catatan sesi menyebut 7 dari 8 sampel kondisi tutup yang diperiksa tampak terbuka, dan tangan terlihat di semua sampel. Ini dugaan penyebab kesalahan pada kelas tutup, belum terbukti.
- Jeda antarkondisi pada sesi aslinya 0,5 detik dan kamera merekam 1 gambar per detik, sehingga jumlah frame per kondisi sedikit.
- Perbedaan antara sebelum dan sesudah koreksi tidak bisa dipisahkan dari perubahan jumlah dan komposisi frame. Saya tidak menguji jendela sesudah dengan geser lain.
- Hasil ini belum diuji pada P04, jadi belum bisa dijadikan klaim performa akhir.