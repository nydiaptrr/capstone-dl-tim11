"""Pemuat citra Tim 11 dari arsip eksperimen dan rekaman kamera web yang tersinkron.

Kontrak penilai:
    TUGAS = "klasifikasi"
    muat(include_test=False) -> (X_train, y_train, X_val, y_val, None, None)

X dikembalikan sebagai float32 [N, C, H, W] yang dinormalisasi memakai rerata/simpangan
baku kanal dari data latih saja. Split validasi dilakukan per kondisi; P04 menjadi uji.
Data citra P04 tidak dibaca kecuali pemanggil final meminta ``include_test=True``.
"""
from __future__ import annotations

import bisect
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

from src.common import manifest, split

TUGAS = "klasifikasi"

# Arsip eksperimen lengkap dan rekaman web yang berjalan bersamaan (lihat log sesi).
SESI = "sesi-20261117-174412"
FOLDER_DATA = manifest.AKAR / "data" / "eksperimen"
FOLDER_SESI = FOLDER_DATA / SESI
FOLDER_KAMERA = FOLDER_DATA / "kamera"
INDEKS_KAMERA = FOLDER_DATA / "kamera_index.csv"

# ROI tetap pada citra rekaman web 640x480: kotak/pintu di tengah bingkai.
# Koordinat Pillow: (kiri, atas, kanan, bawah). Crop membuang sebagian besar area latar.
ROI = (280, 80, 545, 395)
UKURAN = (224, 224)
PARTISIPAN_UJI = "P04"

KELAS = {
    "buka penuh": 0,
    "buka setengah": 1,
    "buka sedikit": 2,
    "tutup": 3,
}

_MEAN_LATIH: np.ndarray | None = None
_STD_LATIH: np.ndarray | None = None

# Koreksi A0/A1 Sprint 2. A1 adalah bawaan untuk semua jalur; A0 mereproduksi
# jendela Sprint 1. Override offset/geser hanya dipakai oleh ablation khusus.
PENYELARASAN_DEFAULT = "sesudah"
JENDELA_SEBELUM_DETIK = (1.0, None)
JENDELA_SESUDAH_DETIK = (9.5, 12.5)


def _rentang_label(
    baris: dict[str, str], penyelarasan: str, *, offset_awal: float | None = None, geser: float = 0.0
) -> tuple[float, float]:
    """Jendela kamera untuk koreksi bersama atau override ablation yang tercatat."""
    mulai = float(baris["t_mulai_host"])
    selesai = float(baris["t_selesai_host"])
    if offset_awal is not None:
        return mulai + offset_awal + geser, selesai + geser
    mode = penyelarasan.strip().lower()
    if mode == "sebelum":
        return mulai + JENDELA_SEBELUM_DETIK[0], selesai
    if mode == "sesudah":
        kiri, kanan = JENDELA_SESUDAH_DETIK
        return mulai + kiri, mulai + kanan
    raise ValueError("TIM11_LABEL_ALIGNMENT harus bernilai 'sebelum' atau 'sesudah'")


def _bagi_kondisi(label: list[dict[str, str]]) -> tuple[set[str], set[str], set[str]]:
    """Split ID kondisi deterministik: P04 uji, validasi per kondisi, sisanya latih."""
    dev = [r for r in label if r["partisipan"] != PARTISIPAN_UJI]
    test = [r for r in label if r["partisipan"] == PARTISIPAN_UJI]
    if not dev or not test:
        raise ValueError(f"label.csv harus memuat partisipan uji {PARTISIPAN_UJI} dan partisipan latih")
    idx_train, idx_val = split.indeks(len(dev), porsi_val=0.1, seed=split.SEED_SPLIT)
    ids_train = {dev[i]["no"] for i in idx_train}
    ids_val = {dev[i]["no"] for i in idx_val}
    ids_test = {r["no"] for r in test}
    if ids_train & ids_val or ids_train & ids_test or ids_val & ids_test:
        raise AssertionError("ID kondisi bocor antarsubset")
    participants_dev = {r["partisipan"] for r in dev if r["no"] in ids_train | ids_val}
    participants_test = {r["partisipan"] for r in test}
    if participants_dev & participants_test:
        raise AssertionError("Partisipan uji muncul di latih/validasi")
    return ids_train, ids_val, ids_test


def _pasangkan_frame(
    label: list[dict[str, str]],
    indeks: list[dict[str, str]],
    penyelarasan: str,
    *,
    label_acuan: list[dict[str, str]] | None = None,
    kecualikan_partisipan: set[str] | None = None,
    offset_awal: float | None = None,
    geser: float = 0.0,
) -> list[tuple[float, dict[str, str], dict[str, str]]]:
    """Cocokkan frame ke tepat satu ID kondisi dan segel blok peserta uji."""
    if penyelarasan.strip().lower() not in {"sebelum", "sesudah"}:
        raise ValueError("TIM11_LABEL_ALIGNMENT harus bernilai 'sebelum' atau 'sesudah'")
    frames = sorted(indeks, key=lambda f: float(f["t_host"]))
    waktu = [float(f["t_host"]) for f in frames]
    acuan = sorted(label_acuan or label, key=lambda r: float(r["t_mulai_host"]))
    mulai_acuan = [float(r["t_mulai_host"]) for r in acuan]
    diblokir = kecualikan_partisipan or set()
    hasil = []
    pemilik_frame: dict[str, str] = {}
    for row in label:
        kiri, kanan = _rentang_label(row, penyelarasan, offset_awal=offset_awal, geser=geser)
        i_awal, i_akhir = bisect.bisect_left(waktu, kiri), bisect.bisect_left(waktu, kanan)
        for i in range(i_awal, i_akhir):
            actual_idx = bisect.bisect_right(mulai_acuan, waktu[i]) - 1
            if actual_idx >= 0:
                actual = acuan[actual_idx]
                if waktu[i] < float(actual["t_selesai_host"]) and actual["partisipan"] in diblokir:
                    continue
            frame = frames[i]
            prior = pemilik_frame.get(frame["berkas"])
            if prior is not None and prior != row["no"]:
                raise ValueError(f"Frame {frame['berkas']} masuk jendela dua kondisi: {prior} dan {row['no']}")
            pemilik_frame[frame["berkas"]] = row["no"]
            hasil.append((waktu[i], frame, row))
    return sorted(hasil, key=lambda item: item[0])


def _baca_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Berkas data tidak ditemukan: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _baca_gambar(nama: str) -> np.ndarray:
    path = FOLDER_KAMERA / nama
    if not path.is_file():
        raise FileNotFoundError(f"Citra {nama} yang tercatat di indeks kamera tidak ditemukan: {path}")
    with Image.open(path) as sumber:
        citra = sumber.convert("RGB")
        if citra.size != (640, 480):
            raise ValueError(f"Resolusi {nama} {citra.size}, diharapkan 640x480 sesuai rekaman web")
        kiri, atas, kanan, bawah = ROI
        if not (0 <= kiri < kanan <= citra.width and 0 <= atas < bawah <= citra.height):
            raise ValueError(f"ROI {ROI} berada di luar ukuran citra {citra.size}")
        potong = citra.crop(ROI).resize(UKURAN, Image.Resampling.BILINEAR)
        return np.asarray(potong, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _normalisasi_latih(X_train: np.ndarray, *lainnya: np.ndarray) -> tuple[np.ndarray, ...]:
    """Standarkan tiap kanal memakai statistik piksel data latih saja, secara in-place."""
    mean = X_train.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)[None, :, None, None]
    std = X_train.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)[None, :, None, None]
    std = np.maximum(std, 1e-6)
    global _MEAN_LATIH, _STD_LATIH
    _MEAN_LATIH, _STD_LATIH = mean.copy(), std.copy()
    X_train -= mean
    X_train /= std
    hasil = [X_train]
    for X in lainnya:
        X -= mean
        X /= std
        hasil.append(X)
    return tuple(hasil)


def balik_normalisasi(X: np.ndarray) -> np.ndarray:
    """Kembalikan citra ke skala RGB 0–1 memakai statistik latih dari pemanggilan ``muat`` terakhir.

    Dipakai TL untuk menerapkan normalisasi ImageNet yang diharapkan backbone pralatih.
    """
    if _MEAN_LATIH is None or _STD_LATIH is None:
        raise RuntimeError("Panggil muat() sebelum balik_normalisasi()")
    return np.clip(np.asarray(X, dtype=np.float32) * _STD_LATIH + _MEAN_LATIH, 0.0, 1.0)


def normalisasi_pakai_latih(X: np.ndarray) -> np.ndarray:
    """Normalisasi batch memakai statistik latih dari pemanggilan ``muat`` terakhir."""
    if _MEAN_LATIH is None or _STD_LATIH is None:
        raise RuntimeError("Panggil muat() sebelum normalisasi_pakai_latih()")
    hasil = (np.asarray(X, dtype=np.float32) - _MEAN_LATIH) / _STD_LATIH
    return hasil.astype(np.float32, copy=False)


def _citra_simulasi(baris: dict[str, str]) -> np.ndarray:
    """Render satu frame sintetis setelah detik pertama untuk smoke test alur model."""
    from PIL import ImageDraw

    kondisi = baris["pintu"].strip().lower()
    if kondisi not in KELAS:
        raise ValueError(f"Label simulasi tidak dikenal: {kondisi!r}")

    # Render pada ukuran kamera meja, lalu pakai ROI dan resize yang sama dengan data primer.
    terang = int(baris["lampu"]) > 0
    latar = (166, 176, 184) if terang else (87, 94, 101)
    meja = (177, 146, 106) if terang else (100, 80, 60)
    panel = (178, 128, 75) if terang else (108, 75, 43)
    tepi = (65, 45, 30)
    gambar = Image.new("RGB", (640, 480), latar)
    gambar_draw = ImageDraw.Draw(gambar)
    gambar_draw.rectangle((0, 385, 639, 479), fill=meja)

    kiri, kanan, atas, bawah = 302, 523, 116, 374
    tengah = (kiri + kanan) // 2
    celah = {"tutup": 2, "buka sedikit": 22, "buka setengah": 82, "buka penuh": 142}[kondisi]
    gambar_draw.rectangle((kiri, atas, kanan, bawah), fill=(48, 38, 30), outline=tepi, width=5)
    gambar_draw.polygon(
        [(kiri, atas), (tengah - celah // 2, atas + 8), (tengah - celah // 2, bawah - 5), (kiri, bawah)],
        fill=panel,
        outline=tepi,
    )
    gambar_draw.polygon(
        [(tengah + celah // 2, atas + 8), (kanan, atas), (kanan, bawah), (tengah + celah // 2, bawah - 5)],
        fill=panel,
        outline=tepi,
    )
    # Garis tepi kotak memberi konteks yang sama, tanpa menyisipkan tangan/partisipan.
    gambar_draw.rectangle((kiri, atas, kanan, bawah), outline=tepi, width=5)
    potong = gambar.crop(ROI).resize(UKURAN, Image.Resampling.BILINEAR)
    return np.asarray(potong, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _muat_simulasi():
    """Muat kondisi dari meja.py dan render citra sintetis untuk uji jalur end-to-end."""
    path = manifest.AKAR / "sesi_simulasi_tim11" / "kondisi_simulasi.csv"
    baris = _baca_csv(path)
    wajib = {"id_kondisi", "partisipan", "pintu", "lampu", "pengulangan"}
    if not baris or not wajib.issubset(baris[0]):
        raise ValueError("CSV simulasi harus memuat id_kondisi, partisipan, pintu, lampu, pengulangan")

    trainval = [r for r in baris if r["partisipan"] != PARTISIPAN_UJI]
    baris_uji = [r for r in baris if r["partisipan"] == PARTISIPAN_UJI]
    if not trainval or not baris_uji:
        raise ValueError(f"Simulasi harus memuat partisipan latih dan partisipan uji {PARTISIPAN_UJI}")
    tr_idx, va_idx = split.indeks(len(trainval), porsi_val=0.1, seed=split.SEED_SPLIT)
    ids_train = {trainval[i]["id_kondisi"] for i in tr_idx}
    ids_val = {trainval[i]["id_kondisi"] for i in va_idx}

    subset = {"train": ([], []), "val": ([], []), "test": ([], [])}
    for r in baris:
        label = r["pintu"].strip().lower()
        if label not in KELAS:
            raise ValueError(f"Label simulasi tidak dikenal: {r['pintu']!r}")
        if r["partisipan"] == PARTISIPAN_UJI:
            nama = "test"
        elif r["id_kondisi"] in ids_val:
            nama = "val"
        elif r["id_kondisi"] in ids_train:
            nama = "train"
        else:
            raise AssertionError(f"Kondisi simulasi tidak masuk subset: {r['id_kondisi']}")
        subset[nama][0].append(_citra_simulasi(r))
        subset[nama][1].append(KELAS[label])

    if not all(subset[k][0] for k in subset):
        raise ValueError(f"Subset simulasi kosong: { {k: len(v[0]) for k, v in subset.items()} }")
    Xtr, ytr = np.stack(subset["train"][0]), np.asarray(subset["train"][1], dtype=np.int64)
    Xva, yva = np.stack(subset["val"][0]), np.asarray(subset["val"][1], dtype=np.int64)
    Xte, yte = np.stack(subset["test"][0]), np.asarray(subset["test"][1], dtype=np.int64)
    Xtr, Xva, Xte = _normalisasi_latih(Xtr, Xva, Xte)
    print(
        f"MODE SIMULASI SINTETIS: {len(baris)} kondisi; "
        f"frame latih/validasi/uji={len(Xtr)}/{len(Xva)}/{len(Xte)}",
        flush=True,
    )
    return Xtr, ytr, Xva, yva, Xte, yte


def muat(*, include_test: bool = False):
    """Muat data sesuai protokol; citra P04 hanya dibaca pada evaluasi final eksplisit."""
    if os.environ.get("TIM11_DATA_MODE", "primer").strip().lower() == "simulasi":
        return _muat_simulasi()

    label = _baca_csv(FOLDER_SESI / "label.csv")
    indeks = _baca_csv(INDEKS_KAMERA)
    if not label or not indeks:
        raise ValueError("label.csv atau indeks kamera kosong")

    wajib_label = {"no", "partisipan", "pintu", "t_mulai_host", "t_selesai_host"}
    wajib_indeks = {"berkas", "t_host"}
    if not wajib_label.issubset(label[0]) or not wajib_indeks.issubset(indeks[0]):
        raise ValueError("Kolom label/indeks tidak sesuai format sesi meja")

    id_latih, id_val, _ = _bagi_kondisi(label)
    penyelarasan = os.environ.get("TIM11_LABEL_ALIGNMENT", PENYELARASAN_DEFAULT).strip().lower()
    if penyelarasan not in {"sebelum", "sesudah"}:
        raise ValueError("TIM11_LABEL_ALIGNMENT harus bernilai 'sebelum' atau 'sesudah'")
    print(f"PENYELARASAN LABEL: {penyelarasan}", flush=True)

    # Jendela khusus model (mis. Transformer J1) berlaku di dalam alignment aktif.
    jendela = os.environ.get("TIM11_DATA_WINDOW", "sprint1").strip().lower()
    if jendela not in {"sprint1", "bingkai_akhir"}:
        raise ValueError(f"Jendela data tidak dikenal: {jendela!r}")
    print(f"JENDELA DATA PRIMER: {jendela}", flush=True)
    kumpulan: dict[str, tuple[list[np.ndarray], list[int]]] = {
        "train": ([], []), "val": ([], []), "test": ([], [])
    }
    kondisi_dengan_frame: set[str] = set()
    label_diproses = label if include_test else [r for r in label if r["partisipan"] != PARTISIPAN_UJI]
    kandidat_frame = _pasangkan_frame(
        label_diproses,
        indeks,
        penyelarasan,
        label_acuan=label,
        kecualikan_partisipan=set() if include_test else {PARTISIPAN_UJI},
    )

    if jendela == "bingkai_akhir":
        terakhir: dict[str, tuple[float, dict[str, str], dict[str, str]]] = {}
        for kandidat in kandidat_frame:
            t, _, row = kandidat
            lama = terakhir.get(row["no"])
            if lama is None or t > lama[0]:
                terakhir[row["no"]] = kandidat
        kandidat_frame = list(terakhir.values())

    for _, frame, row in kandidat_frame:
        nama_kelas = row["pintu"].strip().lower()
        if nama_kelas not in KELAS:
            raise ValueError(f"Label pintu tidak dikenal: {row['pintu']!r}")
        if row["partisipan"] == PARTISIPAN_UJI:
            subset = "test"
        elif row["no"] in id_val:
            subset = "val"
        else:
            subset = "train"
        xs, ys = kumpulan[subset]
        xs.append(_baca_gambar(frame["berkas"]))
        ys.append(KELAS[nama_kelas])
        kondisi_dengan_frame.add(row["no"])

    kondisi_tanpa_frame = {r["no"] for r in label_diproses} - kondisi_dengan_frame
    if kondisi_tanpa_frame:
        contoh = ", ".join(sorted(kondisi_tanpa_frame)[:5])
        raise ValueError(f"Kondisi tanpa citra pada penyelarasan {penyelarasan}: {contoh}")

    subset_wajib = ("train", "val", "test") if include_test else ("train", "val")
    if not all(kumpulan[k][0] for k in subset_wajib):
        jumlah = {k: len(v[0]) for k, v in kumpulan.items()}
        raise ValueError(f"Ada subset tanpa citra cocok; jumlah frame: {jumlah}")

    X_train, y_train = np.stack(kumpulan["train"][0]), np.asarray(kumpulan["train"][1], dtype=np.int64)
    X_val, y_val = np.stack(kumpulan["val"][0]), np.asarray(kumpulan["val"][1], dtype=np.int64)
    if include_test:
        X_test = np.stack(kumpulan["test"][0])
        y_test = np.asarray(kumpulan["test"][1], dtype=np.int64)
        X_train, X_val, X_test = _normalisasi_latih(X_train, X_val, X_test)
    else:
        X_test = y_test = None
        X_train, X_val = _normalisasi_latih(X_train, X_val)
    del kumpulan
    return X_train, y_train, X_val, y_val, X_test, y_test
