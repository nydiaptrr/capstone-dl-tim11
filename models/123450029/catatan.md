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

## Ablation Sprint 2 — data primer

Semua run memakai sesi Sprint 1 yang sama (`sesi-20261117-174412`), split partisipan P04 sebagai uji (tidak dievaluasi), dan satu seed untuk tiap ablation. Berkas hasil ditempatkan di `results/123450029/sprint2/`; `results/123450029/metrics.json` Sprint 1 tidak ditimpa.

### Ablation C — augmentasi ringan

C0 adalah kontrol tanpa augmentasi; C1 menambahkan skala 0,95–1,05, translasi ±4% bidang citra, dan kecerahan faktor 0,90–1,10 dengan bias ±0,03. Tidak ada flip horizontal.

| Varian | Seed | n validasi (frame) | Macro-F1 | Galat tingkat bersebelahan | Galat tingkat >1 | Hasil |
|---|---:|---:|---:|---:|---:|---|
| C0 — tanpa augmentasi | 1 | 37 | 0,248696 | 29,73% | 37,84% | `results/123450029/sprint2/ablation_C0/seed_1/metrics.json` |
| C1 — augmentasi ringan | 1 | 37 | 0,197619 | 43,24% | 32,43% | `results/123450029/sprint2/ablation_C1/seed_1/metrics.json` |

**Kesimpulan C:** pada satu seed dan split ini augmentasi ringan menurunkan macro-F1 sebesar 0,051077; augmentasi tidak dipilih untuk konfigurasi akhir.

### Ablation J — jendela lebar vs satu bingkai akhir

J0 memakai semua frame Sprint 1 pada interval aktual `[t_mulai_host + 1 s, t_selesai_host)`. J1-adaptasi memilih satu frame kamera terakhir yang tersedia pada interval itu untuk tiap kondisi; semua kondisi tetap terwakili. J0 memakai hasil C0 yang sama karena konfigurasi dan seed-nya identik, sehingga tidak dilatih ulang.

Instruksi tugas menyebut J0 9,5–12,5 s dan J1 11–12,5 s setelah mulai kondisi. Arsip sesi ini mencatat tiap kondisi hanya sekitar 3,0 s dan kamera 1 frame/detik, sehingga rentang tersebut berada di luar kondisi. J1-adaptasi adalah uji **bingkai diam terakhir**, bukan implementasi literal rentang 11–12,5 s. Tidak ada koreksi waktu A0/A1 yang dilakukan; geser label harus ditentukan dari uji lonjakan `mutu`, bukan dari F1 model.

Percobaan jendela literal satu detik terakhir (`t_selesai_host - 1 s` sampai `t_selesai_host`) tidak menemukan frame untuk kondisi 79, 81, dan 142. Karena itu J1 memakai satu frame terakhir yang memang tersedia dalam jendela Sprint 1 tiap kondisi, tanpa membuang kondisi.

| Varian | Seed | n validasi (frame/kondisi) | Macro-F1 | Galat tingkat bersebelahan | Galat tingkat >1 | Hasil |
|---|---:|---:|---:|---:|---:|---|
| J0 — jendela Sprint 1 aktual | 1 | 37 frame | 0,248696 | 29,73% | 37,84% | Sama dengan kontrol C0 |
| J1-adaptasi — satu bingkai terakhir/kondisi | 1 | 19 kondisi | 0,364583 | 21,05% | 36,84% | `results/123450029/sprint2/ablation_J1/seed_1/metrics.json` |

Jumlah validasi berbeda (37 frame vs 19 kondisi), jadi selisih macro-F1 bukan perbandingan berpasangan pada jumlah sampel identik. Matriks kebingungan (baris label benar, kolom prediksi; urutan kelas penuh/setengah/sedikit/tutup):

- J0: `[[0,2,6,0],[4,0,0,6],[0,0,7,4],[2,0,1,5]]`; F1 per kelas `[0,000; 0,000; 0,560; 0,435]`.
- J1-adaptasi: `[[1,0,3,0],[1,1,1,2],[0,0,5,1],[2,0,1,1]]`; F1 per kelas `[0,250; 0,333; 0,625; 0,250]`.

**Kesimpulan J:** J1-adaptasi memberi macro-F1 satu-seed lebih tinggi, tetapi ukuran validasi lebih kecil dan kondisi waktu berbeda dari rentang tugas; hasil ini belum membuktikan peningkatan yang stabil.

### Konfigurasi akhir — J1-adaptasi tanpa augmentasi

Dipilih untuk tiga seed sebagai konfigurasi sementara karena J1-adaptasi unggul pada satu-seed ablation ini dan C1 tidak membantu. Tiap run memakai satu frame terakhir dari setiap kondisi setelah detik pertama, tanpa augmentasi. Perintah: `python models/123450029/run.py --seed <1|2|3> --sprint2-final --augmentasi tidak --jendela bingkai_akhir`. Flag ini **bukan** `--final`; data uji tidak dievaluasi.

| Seed | Macro-F1 validasi | Akurasi validasi | n validasi | n_test | data_hash |
|---:|---:|---:|---:|---:|---|
| 1 | 0,364583 | 0,421053 | 19 | 0 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| 2 | 0,174242 | 0,157895 | 19 | 0 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| 3 | 0,169697 | 0,210526 | 19 | 0 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| **Rerata ± simpangan baku sampel** | **0,236174 ± 0,111229** | **0,263158 ± 0,139250** | 19/seed | 0 | sama |

Metrik dan log per seed ada di `results/123450029/sprint2/final/seed_<1|2|3>/`. Hash sama dengan MANIFEST tim; `n_test=0` pada ketiga run.

**Batas interpretasi:** simpangan antar-seed besar, validasi hanya 19 kondisi pada J1, dan pemeriksaan mutu sesi sebelumnya menemukan masalah bukaan/tangan pada sampel kondisi `tutup`. Karena itu hasil adalah pembandingan internal dengan data Sprint 1 apa adanya, bukan bukti bahwa model sudah andal untuk penggunaan meja. J1-adaptasi dan ketidakcocokan rentang waktu 9,5–12,5 s perlu disetujui pembimbing sebelum protokol dibakukan.
