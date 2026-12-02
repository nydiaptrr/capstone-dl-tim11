# Catatan sesi dan pemeriksaan mutu — Tim 11

## Sesi dan sumber data

- Sesi yang dianalisis: `sesi-20261117-174412`, direkam 17 November 2026.
- Berkas label, log, manifest sesi, indeks kamera, dan daftar berkas pembentuk hash dicantumkan dalam [`data/MANIFEST.json`](MANIFEST.json).
- Log sesi menyatakan `simulasi=False` dan 256/256 kondisi selesai. Rekaman kamera web yang tersedia berukuran 640×480 dengan interval sekitar 1 detik; ini berbeda dari rencana 1280×720 setiap 0,5 detik. Pemrosesan memakai ukuran/interval berkas yang benar-benar tersedia.
- Label kelas berasal dari kolom `pintu` (rancangan kondisi), karena meja tidak memiliki sensor pintu. Kolom `pintu_awal` dan `pintu_akhir` kosong; pemeriksaan `pintu_akhir = 0` tidak dapat diterapkan dan tidak boleh disimpulkan dari data sensor.

## Pemeriksaan kelengkapan dan pemrosesan

- **Jumlah kondisi:** 256 total; P01–P04 masing-masing 64. Setiap label desain (`buka penuh`, `buka setengah`, `buka sedikit`, `tutup`) memiliki 64 kondisi.
- **Kecocokan label dan citra:** aturan waktu sesi dan pembuangan 1 detik pertama menghasilkan 513 frame: 348 latih, 37 validasi, 128 uji. `src.protokol.data.muat()` berhasil mengembalikan citra `[N, 3, 224, 224]`.
- **Pemisahan:** P04 seluruhnya menjadi uji; validasi dipisahkan per kondisi dari partisipan selain P04. Normalisasi dihitung dari data latih saja.
- **Kondisi yang dikeluarkan:** tidak ada kondisi yang dikeluarkan dari artefak metrik yang saat ini tercatat. Ini bukan pernyataan bahwa seluruh citra lolos pemeriksaan visual; temuan visual awal di bawah masih perlu ditindaklanjuti.

## Pemeriksaan visual kondisi berlabel `tutup`

- Sensor pintu tidak tersedia, sehingga kriteria pemeriksaan mutu disesuaikan: label desain pada kolom `pintu` menjadi sumber label, dan keadaan tertutup diperiksa dari citra tengah kondisi. Nilai sensor `pintu_akhir` tidak direkayasa atau diisi.
- Pemeriksaan ulang yang dapat direproduksi memilih kondisi `tutup` pertama menurut urutan rekaman untuk setiap kombinasi partisipan (P01–P04) dan lampu (0, 255). Dari frame yang berada setelah detik pertama, dipilih frame yang waktunya paling dekat dengan titik tengah kondisi.

  | Partisipan | Lampu | No. kondisi (`label.csv`) | Frame tengah yang diperiksa | Temuan visual |
  |---|---:|---:|---|---|
  | P01 | 0 | 79 | `f000322.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P01 | 255 | 67 | `f000280.jpg` | Tampak tertutup/nyaris tertutup; tangan terlihat |
  | P02 | 0 | 132 | `f000543.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P02 | 255 | 147 | `f000596.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P03 | 0 | 204 | `f000834.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P03 | 255 | 205 | `f000837.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P04 | 0 | 9 | `f000048.jpg` | Bukaan tampak jelas; tangan terlihat |
  | P04 | 255 | 5 | `f000034.jpg` | Bukaan tampak jelas; tangan terlihat |

- **Ringkasan sampel:** 7/8 tampak masih memiliki bukaan; tangan terlihat pada 8/8. Ini pemeriksaan sampel awal, bukan pemeriksaan seluruh 64 kondisi tutup. Pintu pada sampel P01/lampu 255 tampak tertutup atau nyaris tertutup.
- **Pengecualian data:** belum ada kondisi yang dikeluarkan. Tujuh kondisi yang tampak terbuka dan delapan sampel dengan tangan terlihat ditandai untuk keputusan pembimbing; belum dikeluarkan karena sampel tidak mewakili audit seluruh kondisi dan belum ada keputusan eksklusi. Catatan ini tidak menyatakan mutu visual lulus.
- Tindak lanjut: tinjau sampel dan kondisi tutup lain bersama pembimbing; catat keputusan per ID kondisi/frame (dipertahankan atau dikeluarkan beserta alasan). Jika data berubah/dikeluarkan, perbarui manifest dan hash, lalu latih ulang model yang memakai data tersebut.

## Pemeriksaan `data_hash` dan validitas artefak

- Hash dihitung oleh `src.common.manifest.data_hash()` dari isi semua berkas dalam `data/MANIFEST.json`, diurutkan menurut nama berkas, lalu ditambah parameter `split:2026`. Jangan mengisi hash secara manual.
- Cara hitung ulang dari root repo: `python -c "from src.common import manifest,split; print(manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode()))"`. Untuk memeriksa setiap artefak secara lokal, muat tiap `results/<nim>/metrics.json` sebagai JSON, pastikan memiliki `metrik`, `seed`, dan `data_hash`, lalu cocokkan `data_hash` dengan keluaran perintah tersebut.

- Pemeriksaan programatis terakhir pada artefak yang tersedia menghasilkan hash `b87eda5a3a7d5da25ecc14b3a603dfbd`; `metrics.json` untuk 122450079, 122450088, 123450018, 123450029, dan baseline semuanya cocok. Pemeriksaan ini mengecek JSON, field dasar, metrik numerik, dan kecocokan hash; tombol **Periksa artefak** di DSWorkbench tetap harus dijalankan untuk status validasi resmi aplikasi.
- Tautan langsung artefak: [`metrics.json` 122450079](../results/122450079/metrics.json), [`metrics.json` 122450088](../results/122450088/metrics.json), [`metrics.json` 123450018](../results/123450018/metrics.json), [`metrics.json` 123450029](../results/123450029/metrics.json), dan [`metrics.json` baseline](../results/baseline/metrics.json).

## Ringkasan status

- Pemeriksaan jumlah kondisi, pembacaan data, pemisahan, normalisasi, dan kesamaan hash: **lulus berdasarkan berkas lokal yang diperiksa**.
- Pemeriksaan `pintu_akhir = 0`: **tidak dapat dilakukan**, karena kolom sensor pintu kosong untuk semua kondisi tutup.
- Pemeriksaan visual: **belum lulus/belum tuntas**; temuan awal 7/8 tampak terbuka dan tangan pada 8/8 sampel perlu ditinjau bersama pembimbing dengan ID kondisi/frame yang tercatat.
- Sampai tindak lanjut visual tersebut dicatat, jangan menyatakan semua citra/kondisi lolos mutu. Jika data diubah atau kondisi dikeluarkan, perbarui manifest, hitung ulang `data_hash`, dan jalankan ulang model terkait.
