# Catatan model 123450018

## Alasan optimizer
Saya memakai Adam dengan learning rate 1e-3. Dari Modul 03, SGD sangat bergantung pada learning rate, sedangkan Adam menyesuaikan besar langkah untuk tiap parameter dan bisa berjalan pada learning rate yang jauh lebih kecil. Jadi lebih mudah dipakai, apalagi waktu pelatihan kami terbatas (maksimal 20 menit per run di CPU). Pada Sprint 2 saya tidak membandingkannya dengan SGD atau Momentum, jadi Adam tetap dipakai sampai konfigurasi akhir.

## Regularisasi
Saya memakai Batch Normalization setelah tiap lapisan konvolusi dan Dropout 0,3 sebelum lapisan linear terakhir. Keduanya tidak diuji lepas satu per satu pada Sprint 2, karena ablation yang dipilih adalah augmentasi dan jendela waktu (lihat di bawah).

## Pencarian hyperparameter (tabel)
| Konfigurasi | lr | batch | dropout | epoch | catatan |
|---|---|---|---|---|---|
| awal (Sprint 1) | 1e-3 | 32 | 0,3 | 8 | seed 1: F1-makro 0,261, dijalankan di laptop teman satu tim |
| c0 | 1e-3 | 32 | 0,3 | 8 | dijalankan ulang di laptop saya, seed 1: F1-makro 0,274 |
| e30 | 1e-3 | 32 | 0,3 | 30 | seed 1: F1-makro 0,228 |

## Ablation (>= 2)
Semua ablation memakai seed 1, data, dan split Sprint 1. Metrik utamanya F1-makro. Galat tingkat adalah rata-rata selisih kelas, dengan urutan kelas penuh, setengah, sedikit, tutup. Nilai 0 berarti semua tebakan benar.

| Varian | Perubahan | Epoch | n_val | F1-makro | Akurasi | Galat tingkat | Kesimpulan |
|---|---|---|---|---|---|---|---|
| c0 | acuan: tanpa augmentasi, detik 1-3 | 8 | 37 | 0,274 | 0,270 | 1,00 | acuan |
| c1 | augmentasi geser, skala, dan kecerahan ringan | 8 | 37 | 0,115 | 0,135 | 1,22 | lebih rendah, loss latih hampir tidak turun |
| j1 | hanya detik 2-3 | 8 | 18 | 0,225 | 0,333 | 1,00 | data tinggal separuh (3 kondisi tanpa citra), tidak lebih baik |
| e30 | 30 epoch | 30 | 37 | 0,228 | 0,378 | 0,89 | loss latih turun ke 0,90, tetapi F1 validasi tidak naik |
| e30_aug | 30 epoch dan augmentasi | 30 | 37 | 0,263 | 0,324 | 1,41 | loss latih tetap sekitar 1,33 |

Selisih antarvarian kecil dibanding ukuran validasi (37 frame, dan 18 untuk j1), jadi tidak ada varian yang dapat dikatakan lebih baik dari acuan. Dengan 30 epoch, model hanya semakin menyesuaikan diri dengan data latih tanpa memperbaiki validasi. Augmentasi pada data sekecil ini justru membuat model sulit belajar.

Uji lonjakan (uji_lonjakan.py) tidak menemukan lonjakan perubahan gambar yang jelas pada kondisi yang pintunya berbeda dari kondisi sebelumnya. Satu-satunya petunjuk yang lemah ada di detik 2-3, dan itu yang mendasari j1. Karena tidak ada geser yang dapat dibenarkan dari data, geser label tetap 0 seperti protokol Sprint 1.

## Validasi silang per partisipan
P04 tetap dipegang sebagai data uji, jadi lipatannya hanya tiga (P01, P02, P03), bukan empat. Setiap lipatan memakai seed 1 dan sekitar 128 frame validasi.

| Konfigurasi | P01 | P02 | P03 | Rerata ± sb (F1-makro) |
|---|---|---|---|---|
| c0 (8 epoch) | 0,209 | 0,229 | 0,169 | 0,203 ± 0,03 |
| e30 (30 epoch) | 0,291 | 0,099 | 0,168 | 0,186 ± 0,10 |

Pada partisipan yang belum pernah dilihat model, F1-makro berada di bawah tebakan acak (0,25). Konfigurasi e30 tidak stabil: di lipatan P02 semua frame ditebak sebagai tutup.

## Hasil 3 seed konfigurasi akhir
Konfigurasi akhir adalah c0: 8 epoch, tanpa augmentasi, jendela detik 1-3, geser 0. Saya memilihnya karena tidak ada variasi yang terbukti memperbaiki hasil, dan c0 paling stabil antarlipatan.

| Seed | Akurasi val | F1-makro val |
|---|---|---|
| 1 | 0,270 | 0,274 |
| 2 | 0,216 | 0,173 |
| 3 | 0,216 | 0,138 |
| Rerata ± sb | 0,234 ± 0,03 | 0,195 ± 0,07 |

Masukan model `[N, 3, 224, 224]`, keluaran 4 kelas. data_hash sama dengan MANIFEST tim (b87eda5a3a7d5da25ecc14b3a603dfbd). File metrics.json di repo berisi seed 3, yaitu run terakhir. Data uji (P04) tidak dievaluasi.

## Batas
- Validasi hanya 37 frame, dan kondisi validasinya berasal dari partisipan yang sama dengan data latih.
- Catatan sesi menyebut 7 dari 8 sampel kondisi tutup yang diperiksa tampak terbuka, dan tangan terlihat di semua sampel. Ini dugaan penyebab hasil yang mendekati acak, belum terbukti.
- Jeda antarkondisi pada sesi aslinya 0,5 detik dan kamera merekam 1 gambar per detik, sehingga hanya ada sekitar 2 frame per kondisi.
- CNN dari nol belum melampaui tebakan acak pada data ini, dan ablation yang dicoba tidak mengubah kesimpulan itu.