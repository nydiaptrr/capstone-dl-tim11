# Catatan Model Autoencoder

## Jalur

Autoencoder (AE)

## Arsitektur

Model menggunakan Convolutional Autoencoder yang terdiri dari encoder dan decoder. Encoder mempelajari representasi fitur citra melalui proses kompresi, sedangkan decoder merekonstruksi citra dari representasi laten.

Representasi laten digunakan sebagai masukan classifier sederhana untuk memprediksi empat kondisi bukaan pintu.

## Optimizer

Adam dengan learning rate 0.001.

## Fungsi Loss

Total loss merupakan penjumlahan Mean Squared Error (MSE) untuk rekonstruksi citra dan Cross Entropy untuk klasifikasi.

## Konfigurasi Model

- Ukuran citra: 224 × 224
- Dimensi latent: 128
- Batch size: 32
- Epoch: 20
- Optimizer: Adam
- Learning rate: 0.001

## Hasil Ablation Sprint 2

Eksperimen dilakukan menggunakan data Sprint 1 tanpa pengambilan data ulang. Seluruh eksperimen menggunakan seed 1 dan perangkat CPU laptop. Evaluasi hanya menggunakan data validasi, tanpa menjalankan evaluasi data uji.

### Ablation 1: Pengaruh Penyelarasan Label

Eksperimen membandingkan dua penyelarasan label dengan jendela data yang sama, yaitu `sprint1`.

- A0: frame diambil mulai 1 detik setelah kondisi dimulai hingga kondisi selesai.
- A1: frame diambil pada rentang 9,5–12,5 detik setelah kondisi dimulai.

| Variasi | Jumlah validasi | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| A0 + J0 | 37 | 0.297297 | 0.220539 |
| A1 + J0 | 57 | 0.473684 | 0.457107 |

Hasil menunjukkan bahwa A1 menghasilkan Macro-F1 lebih tinggi dibandingkan A0. Perbedaan jumlah sampel validasi perlu diperhatikan dalam interpretasi hasil.

### Ablation 2: Pengaruh Pemilihan Frame

Eksperimen membandingkan penggunaan seluruh frame yang cocok dengan penggunaan satu frame terakhir pada setiap kondisi. Penyelarasan label menggunakan A1.

- J0: menggunakan seluruh frame yang cocok pada jendela Sprint 1.
- J1: menggunakan satu frame terakhir untuk setiap kondisi.

| Variasi | Jumlah validasi | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| A1 + J0 | 57 | 0.473684 | 0.457107 |
| A1 + J1 | 19 | 0.736842 | 0.725641 |

J1 menghasilkan Macro-F1 lebih tinggi pada eksperimen ini. Namun, jumlah sampel validasinya lebih sedikit karena hanya satu frame terakhir yang digunakan untuk setiap kondisi. Oleh karena itu, hasil tersebut belum dapat dianggap sebagai bukti bahwa J1 selalu lebih baik daripada J0.

### Kesimpulan Ablation

Dari dua eksperimen yang dilakukan, penyelarasan A1 menghasilkan Macro-F1 lebih tinggi daripada A0. Pemilihan satu frame terakhir pada J1 juga menghasilkan Macro-F1 lebih tinggi dibandingkan J0 pada konfigurasi A1.

Untuk evaluasi lanjutan, A1 + J1 dipertimbangkan sebagai konfigurasi kandidat karena menghasilkan Macro-F1 tertinggi. Hasil ini masih perlu diperiksa melalui tiga seed pada konfigurasi akhir. Perbedaan jumlah sampel validasi juga menjadi batasan dalam membandingkan hasil.

### Konsistensi Data

Ketiga eksperimen menggunakan data hash yang sama:

`186c4143b3b86695c5d505e6a91550fb`

Nilai `n_test` pada seluruh eksperimen adalah 0. Dengan demikian, data uji belum digunakan dalam Sprint 2.

## Pengujian Simulasi Sintetis

Pengujian dilakukan menggunakan skrip `uji_simulasi.py` dengan data citra sintetis berukuran 224 × 224 piksel dan empat kelas. Model berhasil menjalankan pelatihan selama tiga epoch tanpa error.
## Evaluasi Konfigurasi Akhir

Konfigurasi A1 + J1 dievaluasi menggunakan tiga seed berbeda pada data validasi.

| Seed | Accuracy | Macro-F1 |
|---|---:|---:|
| 1 | 0.736842 | 0.725641 |
| 2 | 0.684211 | 0.680303 |
| 3 | 0.789474 | 0.770833 |
| Rata-rata | 0.736842 | 0.725592 |
| Standar deviasi | 0.052632 | 0.045265 |

Rata-rata Macro-F1 dari tiga seed adalah 0.725592 dengan standar deviasi 0.045265. Hasil ini menunjukkan performa model pada data validasi untuk konfigurasi A1 + J1. Evaluasi data uji tidak dilakukan pada Sprint 2.

Hasil pengujian:

- Seed: 1
- Jumlah epoch: 3
- Ukuran input: `[8, 3, 224, 224]`
- Ukuran rekonstruksi: `[8, 3, 224, 224]`
- Ukuran output klasifikasi: `[8, 4]`
- Status: Berhasil
- Durasi: 1,86 detik

Pengujian ini membuktikan bahwa alur pelatihan, rekonstruksi, dan klasifikasi dapat berjalan serta menghasilkan dimensi keluaran yang sesuai. Data sintetis tidak digunakan untuk mengukur performa model pada data eksperimen sebenarnya.

Bukti hasil pengujian tersimpan pada `models/122450088/hasil_uji_simulasi.json`.