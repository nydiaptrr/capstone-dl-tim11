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

## Konfigurasi Awal
- Ukuran citra: 224 × 224
- Dimensi latent: 128
- Batch size: 32
- Epoch: 20
- Optimizer: Adam
- Learning rate: 0.001

## Keterbatasan
Run awal pada data primer seed 1 menghasilkan akurasi validasi 0,243243 dan macro-F1 0,241228
pada 37 sampel validasi (durasi 88,7 detik). Masukan model `[N, 3, 224, 224]` dan head
menghasilkan logits untuk empat kelas. Data uji tidak dievaluasi. Tiga seed final, tuning, dan
ablation dikerjakan pada Sprint 2.

## Pengujian Tugas #17

Pengujian dijalankan menggunakan perintah:

`python models/122450088/run.py --seed 1`

PyTorch berhasil diimpor dengan versi 2.15.0+cpu. Namun, proses belum mencapai tahap pelatihan karena berkas label.csv tidak ditemukan pada lokasi `data/eksperimen/sesi-20261117-174412/label.csv`.

Dengan demikian, pengujian seed 1 pada data simulasi belum berhasil diverifikasi. Arsip simulasi yang tersedia hanya memuat `kondisi_simulasi.csv`, sedangkan arsip rekaman kamera web tidak menyertakan label kondisi. Hasil metrik pada bagian sebelumnya merupakan hasil run terdahulu pada data primer dan bukan hasil pengujian simulasi ini.
