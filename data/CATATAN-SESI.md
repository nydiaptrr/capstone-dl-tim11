# Catatan sesi dan pemeriksaan mutu — Tim 11

## Sesi yang digunakan

- Sesi: `sesi-20261117-174412`, direkam 17 November 2026.
- Sumber: arsip eksperimen dan rekaman web yang waktunya berjalan bersamaan; rincian berkas tercantum di `data/MANIFEST.json`.
- Status perekaman: `simulasi=False`. Log mencatat rekaman kamera web berjalan selama eksperimen dan 256/256 kondisi selesai.
- Rencana mencatat jeda persiapan 0,5 detik dan kamera rencana 1280×720 setiap 0,5 detik. Arsip kamera web aktual yang dipakai berukuran 640×480 dengan interval 1 detik. Perbedaan ini dicatat; pemuat data mengikuti karakteristik arsip aktual.

## Pemeriksaan jumlah dan kelengkapan

- Total 256 kondisi, sesuai rancangan.
- P01, P02, P03, dan P04 masing-masing memiliki 64 kondisi.
- Tiap label desain (`buka penuh`, `buka setengah`, `buka sedikit`, `tutup`) memiliki 64 kondisi.
- Pencocokan waktu label dengan indeks kamera dan aturan membuang satu detik awal menghasilkan 513 frame: 348 latih, 37 validasi, dan 128 uji. Pemanggilan `src.protokol.data.muat()` berhasil; bentuk citra setiap subset `[N, 3, 224, 224]`.
- Tidak ada kondisi yang dikeluarkan: seluruh 256 kondisi memiliki sekurangnya satu frame setelah pemotongan waktu. Log mencatat putusnya sambungan Wi-Fi ESP32 sebentar, lalu tersambung kembali; log juga mencatat semua kondisi selesai.
- Uji dikelompokkan berdasarkan partisipan P04. Validasi dipisahkan per kondisi dari partisipan selain P04. Normalisasi memakai statistik latih.

## Pengecualian dan batas pemeriksaan

- Kolom `pintu_awal` dan `pintu_akhir` kosong karena meja tidak memakai sensor pintu. Secara khusus, `pintu_akhir` kosong pada seluruh 64 baris berlabel `tutup`; karena itu pemeriksaan bahwa nilainya 0 tidak dapat dilakukan pada data ini. Label `tutup` berasal dari rancangan kondisi (`pintu`), bukan pengukuran sensor. Tidak ada nilai yang diisi atau diubah secara artifisial.
- Pemeriksaan visual awal dilakukan 30 Nov 2026 pada dua kondisi `tutup` yang dipilih acak per partisipan (seed pemilihan 2026), memakai frame terdekat ke titik tengah setelah detik pertama dibuang. Kondisi/frame yang diperiksa: P01 no. 78 (`f000318.jpg`) dan 89 (`f000357.jpg`); P02 no. 142 (`f000578.jpg`) dan 184 (`f000725.jpg`); P03 no. 223 (`f000900.jpg`) dan 248 (`f000987.jpg`); P04 no. 49 (`f000187.jpg`) dan 47 (`f000180.jpg`).
- Dari 8 citra sampel, 7 tampak menunjukkan celah/bukaan yang jelas meski label desainnya `tutup`; satu sampel (P04 no. 49) tampak tertutup dari depan, tetapi tangan masih terlihat. Tangan partisipan tampak di semua 8 sampel. Ini adalah temuan awal yang mengindikasikan kemungkinan ketidakcocokan antara label desain, waktu/frame, dan keadaan pintu; pemeriksaan mutu visual **belum lulus**. Sampel ini belum cukup untuk menentukan penyebab atau menghapus kondisi.
- Belum ada kondisi yang dikeluarkan dari dataset. Tandai delapan kondisi di atas untuk pemeriksaan ulang bersama tim/pengelola; jangan menghapus atau mengganti label tanpa keputusan dan alasan yang dicatat. Seluruh 256 kondisi tetap dihitung dalam data saat ini. Perbedaan resolusi/interval kamera dan kolom sensor pintu kosong juga merupakan pengecualian yang dicatat.

Kriteria mutu untuk label yang tersedia: hitung jumlah kondisi dari `partisipan`, `pintu`, `lampu`, dan `ulangan`; untuk keadaan fisik `tutup`, gunakan tinjauan visual frame tengah dan jangan memakai `pintu_akhir` sebagai nilai ukur karena sensor tidak tersedia. Jika pemeriksaan menemukan ketidakcocokan, catat ID kondisi, keputusan tindak lanjut, dan alasannya sebelum menetapkan pengecualian.

## `data_hash` yang digunakan

Hash dihitung dari berkas yang tercantum di `data/MANIFEST.json` beserta parameter split `2026`. Nilainya:

`b87eda5a3a7d5da25ecc14b3a603dfbd`

Nilai pada `results/<nim>/metrics.json` per 28 November 2026:

| NIM/artefak | `data_hash` |
|---|---|
| 122450079 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| 122450088 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| 123450018 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| 123450029 | `b87eda5a3a7d5da25ecc14b3a603dfbd` |
| baseline tim | `b87eda5a3a7d5da25ecc14b3a603dfbd` |

Semua anggota yang memiliki artefak metrik di repo saat pemeriksaan memakai hash yang sama. Untuk menjaga kesamaan, setiap anggota perlu memastikan berkas lokalnya berasal dari manifest dan revisi data tim yang sama.

Cara reproduksi hash pada setiap checkout (termasuk seed split yang dipakai evaluator):

```powershell
python -c "from src.common.manifest import data_hash; from src.common import split; print(data_hash(f'split:{split.SEED_SPLIT}'.encode()))"
```

Setiap anggota membandingkan hasil perintah tersebut dengan `data_hash` dalam `results/<nim>/metrics.json`. Hash harus sama antaranggota dan dengan tabel di atas; bila berbeda, jangan gabungkan hasil sebelum manifest/berkas sumber disamakan.
