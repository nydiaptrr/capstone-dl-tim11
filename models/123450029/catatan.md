# Catatan model Transformer — 123450029

## Arsitektur dan ukuran masukan/keluaran

`run.py` memakai Transformer encoder citra kecil. Citra RGB 224×224 dibagi oleh convolutional
patch embedding menjadi 196 token berukuran 16×16, ditambah satu token klasifikasi. Encoder
memiliki 2 lapisan, 4 attention head, embedding 64, dan feed-forward 128. Head linear menghasilkan
logit untuk 4 kelas bukaan. Bentuk masukan `[N, 3, 224, 224]`; bentuk keluaran `[N, 4]`.

## Alasan optimizer

AdamW (`lr=3e-4`, `weight_decay=1e-4`) dipakai untuk mengoptimalkan encoder dan classifier.
Pemisahan weight decay dari pembaruan gradien membantu regularisasi bobot Transformer.

## Regularisasi

Dropout 0,1 pada encoder dan 0,2 pada head; weight decay AdamW sebesar `1e-4`. Checkpoint dengan
loss validasi terendah dipakai untuk prediksi validasi.

## Konfigurasi uji awal

| Parameter | Nilai |
|---|---:|
| Patch | 16×16 |
| Dimensi embedding | 64 |
| Lapisan encoder / attention head | 2 / 4 |
| Dimensi feed-forward | 128 |
| Batch / epoch maksimum | 16 / 8 |
| Learning rate / weight decay | 0,0003 / 0,0001 |

## Hasil awal

Perintah `python models/123450029/run.py --seed 1` dijalankan ulang pada 29 Nov 2026 dan
menyelesaikan 8/8 epoch. Bukti output terminal disimpan di `results/123450029/run_seed1.log`.
Run menulis `results/123450029/metrics.json` dan `pred_val.npy`. Hasil validasi: akurasi
0,324324, macro-F1 0,248696, durasi 80,9 detik, 37 sampel validasi. Ini satu seed awal,
bukan hasil tiga seed; data uji tidak dievaluasi.

Run di atas tanpa flag `--simulasi`, sehingga memakai sesi meja aktual
`sesi-20261117-174412`. Log tersebut bukan bukti uji simulasi. Data hash hasil primer
`b87eda5a3a7d5da25ecc14b3a603dfbd`.

## Smoke test simulasi sintetis

Perintah `python models/123450029/run.py --seed 1 --simulasi` menyelesaikan 8/8 epoch pada 29
Nov 2026 memakai 256 kondisi di `sesi_simulasi_tim11/kondisi_simulasi.csv`. Simulator meja hanya
menyediakan daftar kondisi, bukan citra kamera; karena itu loader merender satu citra sintetis
640×480 dari label desain tiap kondisi, lalu menerapkan crop dan resize yang sama. Setiap gambar
adalah sampel sintetis untuk kondisi tersebut; simulasi ini tidak menguji urutan frame atau mutu
model pada citra meja nyata.

Split simulasi: 173 latih, 19 validasi, 64 uji (P04 ditahan sebagai uji). Hasil seed 1 pada
validasi sintetis: akurasi 1,000000 dan F1-makro 1,000000, durasi 70,8 detik. Skor tinggi ini
hanya menunjukkan alur muat-latih-evaluasi berjalan; **bukan hasil performa yang boleh dibandingkan**.
Hash manifest simulasi `1ef80b2d55aebcb43be0e526708db66e`. Log terminal, prediksi validasi, dan
metrik simulasi disimpan terpisah di `results/123450029/simulasi/`; jangan gabungkan ke tabel
Sprint 1 atau ganti metrik primer.

## Pencarian hyperparameter dan ablation

Belum dilakukan; dicatat untuk Sprint 2 bersama tiga seed konfigurasi final.
