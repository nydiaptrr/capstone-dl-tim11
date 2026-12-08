# Catatan model 122450079

Jalur: TL (transfer learning), ResNet18 ImageNet pralatih dibekukan dan head linear dilatih.
Run primer seed 1 sudah selesai. Bobot resmi ResNet18 disimpan pada cache PyTorch lokal, tidak
di-commit ke repositori.

## Alasan optimizer

Adam dengan lr 1e-3 untuk melatih head linear di atas fitur ResNet18 yang dibekukan. Adam dipilih karena tidak terlalu sensitif terhadap skala fitur dan cepat konvergen pada head sederhana; SGD biasa butuh penyetelan lr dan momentum lebih teliti. Nilai lr ini masih awal dan akan diuji (lihat tabel).

## Regularisasi

Saat ini belum ada regularisasi eksplisit (weight decay 0, tanpa dropout). Backbone yang dibekukan sudah membatasi jumlah parameter yang dilatih (hanya head 512 -> jumlah kelas). Akan dicoba weight decay pada head setelah data meja ada.

## Pencarian hyperparameter (tabel)

| Konfigurasi | lr | epoch | batch | weight decay | val acc | val macro-F1 |
|---|---|---|---|---|---|---|
| Awal (backbone beku) | 1e-3 | 20 | 128 | 0 | 0,270270 | 0,236957 |
| Rencana | 1e-4 | 20 | 128 | 0 | - | - |
| Rencana | 1e-3 | 40 | 128 | 1e-4 | - | - |

## Ablation (>= 2)
## Ablation (>= 2)

Dua faktor ablation telah diuji menggunakan seed 1 pada data primer:

1. Backbone beku vs membuka `layer4` (fine-tuning sebagian).
2. Dengan vs tanpa weight decay pada classification head.

Hasil eksperimen, metrik, dan kesimpulan dijelaskan pada bagian Ablation Sprint 2 – Seed 1.

## Hasil 3 seed konfigurasi akhir

Konfigurasi awal pada data primer meja. Belum hasil konfigurasi final tiga seed.

| Seed | val acc | val macro-F1 |
|---|---|---|
| 1 | 0,270270 | 0,236957 |
| 2 | - | - |
| 3 | - | - |

## Praproses dan ukuran model

- Masukan model: citra 224x224, 3 kanal (1 kanal diulang jadi 3, resize bilinear), normalisasi mean/std ImageNet.
- Keluaran: jumlah kelas dari label latih (klasifikasi; 4 kelas pada data primer).
- Fitur diekstrak sekali dari backbone beku, lalu hanya head linear yang dilatih (cepat di CPU laptop).

Run `python models/122450079/run.py --seed 1` selesai pada data primer: 37 sampel validasi,
macro-F1 0,236957, durasi 28,1 detik. Data uji tidak dievaluasi. Citra dari pemuat data
distandardisasi memakai latih saja; sebelum backbone, dibalik ke RGB 0–1 memakai statistik latih
yang sama, lalu dinormalisasi sesuai ImageNet.

## Ablation Sprint 2 – Seed 1

Seluruh eksperimen menggunakan data primer Sprint 1 dengan pembagian data yang sama, yaitu 348 data training dan 37 data validation. Evaluasi hanya dilakukan pada validation set tanpa menggunakan test set. Seluruh eksperimen menggunakan seed 1 dan data hash `186c4143b3b86695c5d505e6a91550fb`.

### 1. Hasil Eksperimen

| Kode | Backbone | Weight Decay Head | Seed | Validation Accuracy | Macro-F1 | Durasi (detik) |
|---|---|---:|---:|---:|---:|---:|
| A0 | Frozen | 0 | 1 | 0.270270 | 0.252383 | 24.31 |
| A1 | Fine-tuning layer4 | 0 | 1 | 0.270270 | 0.288889 | 789.74 |
| B0 | Frozen | 0.0001 | 1 | 0.270270 | 0.252383 | 25.68 |
| B1 | Fine-tuning layer4 | 0.0001 | 1 | 0.243243 | 0.183258 | 609.13 |

### 2. Ablation A – Pengaruh Fine-Tuning Backbone

Eksperimen membandingkan backbone ResNet18 yang seluruhnya dibekukan dengan backbone yang dilakukan fine-tuning pada bagian `layer4`, menggunakan weight decay sebesar 0.

Hasil menunjukkan bahwa fine-tuning `layer4` meningkatkan macro-F1 dari 0.252383 menjadi 0.288889, sedangkan validation accuracy tetap sebesar 0.270270. Dengan demikian, pembukaan sebagian backbone memberikan peningkatan macro-F1 sebesar 0.036506 pada eksperimen seed 1.

### 3. Ablation B – Pengaruh Weight Decay

Eksperimen membandingkan penggunaan weight decay sebesar 0 dan 0.0001 pada classification head.

Pada backbone frozen, perubahan weight decay tidak menghasilkan perubahan nilai validation accuracy maupun macro-F1. Sementara itu, pada konfigurasi fine-tuning `layer4`, penggunaan weight decay 0.0001 menghasilkan macro-F1 sebesar 0.183258, lebih rendah dibandingkan konfigurasi tanpa weight decay yang memperoleh 0.288889.

Hasil ini menunjukkan bahwa penggunaan weight decay 0.0001 belum memberikan peningkatan performa pada konfigurasi yang diuji.

### 4. Kesimpulan Sementara

Berdasarkan empat eksperimen dengan seed 1, konfigurasi fine-tuning `layer4` tanpa weight decay memperoleh macro-F1 tertinggi, yaitu 0.288889. Konfigurasi tersebut menjadi kandidat untuk evaluasi lanjutan menggunakan tiga seed.

Hasil ini masih bersifat sementara karena evaluasi hanya menggunakan 37 data validation dan satu seed. Selain itu, ukuran batch pada konfigurasi frozen dan fine-tuning berbeda, sehingga perbandingan pengaruh backbone belum sepenuhnya terisolasi dari pengaruh ukuran batch.

Eksperimen ini merupakan ablation pada komponen model, bukan eksperimen temporal shift, window, atau augmentasi. Tidak ada evaluasi pada test set dalam rangkaian eksperimen ini.

## Ablation Baseline Non-DL – HOG + Color Histogram

### 1. Metode

Baseline non-DL menggunakan ekstraksi fitur histogram warna RGB dan Histogram of Oriented Gradients (HOG), kemudian diklasifikasikan menggunakan Random Forest dengan 300 pohon.

Jumlah fitur yang dihasilkan adalah 6.132 fitur per citra. Seluruh eksperimen menggunakan data primer yang sama, yaitu 348 data training dan 37 data validation.

### 2. Ablation Class Weight

Ablation dilakukan dengan membandingkan dua konfigurasi Random Forest menggunakan seed 1.

| Konfigurasi | Class Weight | Seed | Validation Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| HOG + Color | balanced | 1 | 0.270270 | 0.220833 |
| HOG + Color | none | 1 | 0.297297 | 0.278938 |

Konfigurasi tanpa class weight memperoleh macro-F1 lebih tinggi sebesar 0.058105 dibandingkan konfigurasi balanced. Oleh karena itu, konfigurasi tanpa class weight dipilih untuk evaluasi tiga seed.

### 3. Evaluasi Tiga Seed

| Seed | Validation Accuracy | Macro-F1 |
|---|---:|---:|
| 1 | 0.297297 | 0.278938 |
| 2 | 0.270270 | 0.234091 |
| 3 | 0.297297 | 0.265476 |
| Mean ± SD | 0.2883 ± 0.0156 | 0.2595 ± 0.0230 |

Standar deviasi menggunakan sample standard deviation.

### 4. Kesimpulan

Pada eksperimen ablation seed 1, konfigurasi Random Forest tanpa class weight menghasilkan macro-F1 lebih tinggi dibandingkan konfigurasi balanced. Konfigurasi tanpa class weight kemudian dievaluasi menggunakan tiga seed dan memperoleh rata-rata validation macro-F1 sebesar 0.2595 dengan standar deviasi 0.0230.

Seluruh eksperimen menggunakan data hash `186c4143b3b86695c5d505e6a91550fb`, 37 data validation, dan tidak menggunakan test set. Hasil ini digunakan sebagai baseline non-DL untuk perbandingan dengan model deep learning.

## Evaluasi Konfigurasi Final Transfer Learning

Konfigurasi terpilih: A1_layer4_wd0
- Backbone: ResNet18 pretrained ImageNet
- Layer yang dilatih: layer4 dan fully connected head
- Learning rate layer4: 1e-4
- Learning rate head: 1e-3
- Weight decay head: 0
- Epoch: 20
- Batch size: 32
- Data training: 348
- Data validasi: 37
- Evaluasi data test: tidak dilakukan

| Seed | Validation Accuracy | Macro-F1 | Durasi (detik) |
|---|---:|---:|---:|
| 1 | 0.270270 | 0.288889 | 789.74 |
| 2 | 0.324324 | 0.301452 | 798.03 |
| 3 | 0.216216 | 0.221935 | 841.29 |
| Rata-rata | 0.270270 | 0.270759 | 809.69 |
| Standar deviasi (sampel) | 0.054054 | 0.042747 | - |

Hasil menunjukkan bahwa konfigurasi A1 menghasilkan rata-rata
macro-F1 sebesar 0.270759 pada tiga seed. Nilai ini sedikit lebih
tinggi dibandingkan konfigurasi Transfer Learning frozen sebelumnya
yang menghasilkan rata-rata macro-F1 sebesar 0.263659. Namun,
perbedaan tersebut relatif kecil dan performa masih bervariasi
antar-seed.

Seluruh evaluasi menggunakan data validasi. Data test tidak digunakan.
