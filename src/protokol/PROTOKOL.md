# Protokol data dan evaluasi — Tim 11

## Kasus dan sumber data

Klasifikasi empat tingkat bukaan pintu lemari/kotak penyimpanan dari citra kamera meja. Label
berasal dari rancangan kondisi (`pintu` di `label.csv`), bukan sensor pintu: `buka_penuh` (sekitar
90°), `buka_setengah` (sekitar 45°), `buka_sedikit` (celah beberapa sentimeter), dan `tutup`.
Kolom `pintu_awal` dan `pintu_akhir` memang kosong karena meja tidak memakai sensor pintu.

Data primer yang dipakai adalah sesi `data/eksperimen/sesi-20261117-174412` tanggal 17 Nov 2026,
dipasangkan dengan rekaman web `data/eksperimen/kamera/` dan `kamera_index.csv`. Log eksperimen
menyatakan rekaman web Tim 11 berjalan saat sesi. `label.csv` berisi 256 kondisi: P01–P04
masing-masing 64 kondisi, dan tiap kelas memiliki 64 kondisi.
Data simulasi hanya untuk
menyiapkan dan memeriksa alur pemotongan/pemuatan; data simulasi tidak masuk tabel komparasi
utama, pemilihan jalur, atau evaluasi purwarupa. Data sekunder boleh dipakai untuk pralatih,
augmentasi, atau evaluasi tambahan, tetapi hasil utama wajib memakai data uji meja.
Lokasi sesi, versi, dan daftar berkas yang dipakai dicatat di `data/MANIFEST.json`.

## Akuisisi dan praproses

- Setiap partisipan adalah satu blok; rancangan terdiri atas 4 partisipan × 64 kondisi.
- Tiap partisipan menjalani 4 kondisi pintu × 2 taraf lampu (0 dan 255) × 8 ulangan. Satu
  kondisi berlangsung 3 detik dengan jeda antarkondisi 1,5 detik agar partisipan sempat menarik
  tangan keluar dari bingkai. Jeda 1,5 detik dikonfirmasi oleh Penjaga Data pada 23 Nov 2026;
  persetujuan pembimbing tetap dicatat lewat PR protokol. Catatan `rencana.yaml` sesi 17 Nov yang
  sudah direkam justru mencantumkan `jeda_detik: 0.5`; protokol 1,5 detik tidak boleh dianggap
  sebagai pengaturan sesi tersebut.
- Rekaman web aktual adalah 640×480 setiap 1 detik. Cocokkan `t_host` di `kamera_index.csv`
  dengan jendela label aktif di bagian Koreksi Protokol Sprint 2. Jendela sebelum koreksi
  membuang detik pertama; jendela sesudah koreksi memakai rentang 9,5–12,5 detik.
- Crop tetap ROI `(280, 80, 545, 395)` pada citra kamera web (format kiri, atas, kanan, bawah),
  lalu ubah ke RGB 224×224. ROI dipusatkan pada kotak dan sama untuk semua citra/model.
- Selama kondisi, pintu diatur sebelum kondisi dimulai dan tangan/badan/bayangan partisipan berada
  di luar bingkai. Pantulan lampu pada pintu diperiksa sebagai potensi petunjuk palsu.
- Pemeriksaan mutu memakai kolom desain yang tersedia: pastikan setiap partisipan memiliki 64
  kondisi dan label `pintu`, `lampu`, serta `ulangan` sesuai rancangan. Karena tidak ada sensor
  pintu, `pintu_awal`/`pintu_akhir` kosong dan tidak dipakai untuk mensyaratkan nilai nol. Periksa
  beberapa frame tengah yang berlabel `pintu=tutup` secara acak secara visual; catat ID/frame,
  kesesuaian tampilan, dan tindak lanjut untuk setiap ketidakcocokan di `data/CATATAN-SESI.md`.

## Koreksi protokol Sprint 2 — status L2

Pembimbing menetapkan bahwa label isyarat kondisi `k` perlu disejajarkan dengan citra yang
memperlihatkan pintu sekitar 10 detik kemudian. Untuk seluruh jalur, `src.protokol.data.muat()`
memakai jendela terkoreksi **[t_mulai_host + 9,5 s, t_mulai_host + 12,5 s)** sebagai bawaan.
Ini menggantikan jendela Sprint 1 **[t_mulai_host + 1 s, t_selesai_host)**. Keduanya dapat
dipilih tanpa mengubah berkas data:

| Varian | Sakelar | Jendela per label | Penggunaan |
|---|---|---|---|
| A0 — sebelum koreksi | `TIM11_LABEL_ALIGNMENT=sebelum` | `[mulai + 1 s, selesai)` | Ablation pembanding; reproduksi pemotongan Sprint 1 |
| A1 — sesudah koreksi | `TIM11_LABEL_ALIGNMENT=sesudah` (bawaan) | `[mulai + 9,5 s, mulai + 12,5 s)` | Protokol terkoreksi untuk semua jalur |

Di PowerShell, jalankan ablation dengan `$env:TIM11_LABEL_ALIGNMENT='sebelum'` untuk A0 dan
`$env:TIM11_LABEL_ALIGNMENT='sesudah'` untuk A1 sebelum menjalankan model. Catat F1-makro
validasi dan konfigurasi yang dipakai; jangan memilih offset berdasarkan F1. Penetapan jendela
berasal dari temuan pergeseran di pemeriksaan mutu. Data sesi Sprint 1 tetap dipakai apa adanya,
tanpa rekaman ulang.

Pemuat menolak frame yang masuk ke jendela dua ID kondisi agar satu frame tidak menggandakan
label. Sakelar `TIM11_DATA_WINDOW` yang sudah dipakai Transformer (`sprint1` atau `bingkai_akhir`)
diterapkan di dalam jendela alignment aktif. Pemuat khusus CNN Sprint 2 mendelegasikan pencocokan
frame ke helper yang sama di `src/protokol/data.py`. Split validasi tetap per kondisi; seluruh
blok P04 tetap menjadi uji. Selama Sprint 2,
`muat()` tidak membuka citra P04 dan mengembalikan `X_test=None, y_test=None`; hanya pemanggilan
final eksplisit `muat(include_test=True)` yang membuka data tersebut. Uji regresi di
`tests/test_protokol_data.py` menggunakan data sintetis, bukan citra uji P04.

Untuk README/laporan, samarkan wajah yang terlihat pada citra. Pertahankan pemeriksaan uji geser
di `data/CATATAN-SESI.md`. Jangan mengejar metrik per taraf lampu karena lampu tidak terlihat di
bingkai, dan jangan memakai P04 untuk memilih pergeseran, filter, atau konfigurasi model.

## Pembagian data dan evaluasi

`TUGAS = "klasifikasi"`. Indeks label tetap: `buka_penuh` = 0, `buka_setengah` = 1,
`buka_sedikit` = 2, `tutup` = 3.

- Tahan seluruh blok partisipan `P04` sebagai data uji; tidak satu pun kondisi/frame dari P04
  boleh masuk latih atau validasi. ID partisipan untuk ketiga subset dicatat agar irisan ID
  latih–uji dapat diperiksa otomatis.
- Dari tiga partisipan lain, pisahkan 10% **kondisi** (bukan frame secara terpisah) sebagai
  validasi menggunakan `src.common.split.indeks` dengan seed 2026. Semua frame dari satu kondisi
  harus berada pada subset yang sama. Sisa kondisi menjadi data latih.
- Baseline Sprint 1 sebelum koreksi menghasilkan 513 frame: 348 latih, 37 validasi, dan 128 uji;
  kondisi terbagi 173 latih, 19 validasi, dan 64 uji. Jumlah ini khusus jendela Sprint 1, bukan
  ukuran hasil penyelarasan Sprint 2. Untuk eksperimen Sprint 2, hitung ulang dari jendela aktif
  dan laporkan ukurannya; pemuatan standar hanya membaca P01–P03. Smoke check pemuat pada jendela
  A1 menghasilkan 518 citra latih dan 57 validasi (173/19 kondisi); A0 menghasilkan 348/37.
  Ukuran P04 tidak dihitung pada smoke check karena data ujinya disegel.
- Hitung statistik normalisasi kanal hanya dari frame latih setelah crop dan resize; terapkan
  statistik yang sama tanpa menghitung ulang pada validasi maupun uji.
- Metrik utama komparasi adalah F1-makro. Laporkan rerata ± simpangan baku dari tiga seed pada
  konfigurasi final, serta ukuran ONNX (KB) dan latensi (ms) di laptop meja. Data uji meja
  dievaluasi sekali oleh Penjaga Data pada sprint terakhir (`--final`).
- Pembanding non-DL: histogram warna + HOG + Random Forest. Jalur tim: CNN, Transfer Learning,
  Transformer, dan Autoencoder.

| Butir | Ketetapan |
|---|---|
| Ukuran latih / validasi / uji | Sprint 1 sebelum koreksi: 348 / 37 / 128 frame (173 / 19 / 64 kondisi); ukuran Sprint 2 dihitung dari jendela yang dipakai, tanpa membaca P04 |
| Anggaran komputasi | Maksimal 20 menit CPU laptop per run, kecuali disetujui lain oleh pembimbing |
| Hash data saat dibekukan | Diisi setelah manifest final dan baseline dijalankan; ambil dari `results/baseline/metrics.json` |
| Jeda antarkondisi | Sesi aktual: 0,5 detik menurut `rencana.yaml`. Protokol untuk akuisisi berikutnya: 1,5 detik, dikonfirmasi Penjaga Data 23 Nov 2026; persetujuan pembimbing dicatat lewat PR. |
| Persetujuan pembimbing / PR | Belum tercatat; lengkapi tautan PR dan tanggal setelah diajukan/disetujui |

## Batas implementasi saat ini

`src/protokol/data.py` membaca frame web dan label eksperimen berdasarkan waktu, menerapkan
penyelarasan label terpilih, menerapkan ROI tetap, membagi uji per partisipan dan validasi per
kondisi, lalu menstandarkan kanal menggunakan statistik data latih saja. Panggilan standar
tidak membaca citra P04; P04 hanya dimuat saat `include_test=True` untuk evaluasi final. Rekaman
web yang digunakan memang
640×480 tiap 1 detik; ini karakteristik data yang dikumpulkan, sementara konfigurasi rencana meja
menyebut 1280×720 tiap 0,5 detik. `data_hash` final dihasilkan setelah baseline berjalan.
Dokumen ini masih draf dan belum diajukan lewat pull request.

## Konfigurasi akhir Transformer Sprint 2

Konfigurasi akhir Transformer yang tercatat sebelum koreksi L2 memakai J1-adaptasi tanpa augmentasi pada arsip sesi 17 Nov; tidak ada rekaman ulang. Hasil itu memilih satu frame terakhir dari jendela Sprint 1 `[t_mulai_host + 1 s, t_selesai_host)`. Nilai tersebut adalah hasil historis sebelum sakelar koreksi bersama ditambahkan. Run Sprint 2 sesudah PR protokol ini memakai A1 `[t_mulai_host + 9,5 s, t_mulai_host + 12,5 s)`; J1 kemudian memilih satu frame terakhir di dalam jendela A1. Jangan menyajikan metrik historis sebagai hasil A1. Pemilihan final tetap harus divalidasi ulang memakai data validasi; P04 tidak digunakan.
