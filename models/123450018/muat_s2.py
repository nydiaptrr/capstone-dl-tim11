"""Pemuat data untuk ablation Sprint 2."""
from __future__ import annotations

import numpy as np
import os

from src.common import split
from src.protokol import data


def muat_s2(offset_awal: float = 1.0, lipat: str | None = None, geser: float = 0.0):
    label = data._baca_csv(data.FOLDER_SESI / "label.csv")
    indeks = data._baca_csv(data.INDEKS_KAMERA)

    dev = [r for r in label if r["partisipan"] != data.PARTISIPAN_UJI]
    id_dev = {r["no"] for r in dev}
    if lipat is None:
        _, va_idx = split.indeks(len(dev), porsi_val=0.1, seed=split.SEED_SPLIT)
        id_val = {dev[i]["no"] for i in va_idx}
    else:
        id_val = {r["no"] for r in dev if r["partisipan"] == lipat}
        if not id_val:
            raise ValueError(f"Partisipan {lipat} tidak ada di data latih/validasi")

    xs = {"train": [], "val": []}
    ys = {"train": [], "val": []}
    ada = set()
    penyelarasan = os.environ.get("TIM11_LABEL_ALIGNMENT", data.PENYELARASAN_DEFAULT)
    # Parameter offset/geser lama tetap tersedia untuk ablation khusus, tetapi
    # pasangan frame-label dan proteksi P04 tetap dijalankan oleh pemuat bersama.
    override_offset = offset_awal if offset_awal != 1.0 or geser != 0.0 else None
    kandidat = data._pasangkan_frame(
        dev,
        indeks,
        penyelarasan,
        label_acuan=label,
        kecualikan_partisipan={data.PARTISIPAN_UJI},
        offset_awal=override_offset,
        geser=geser if override_offset is not None else 0.0,
    )

    for _, fr, r in kandidat:
        nama = "val" if r["no"] in id_val else "train"
        xs[nama].append(data._baca_gambar(fr["berkas"]))
        ys[nama].append(data.KELAS[r["pintu"].strip().lower()])
        ada.add(r["no"])

    kosong = id_dev - ada
    if kosong:
        print(f"Peringatan: {len(kosong)} kondisi tidak punya citra pada jendela ini", flush=True)
    if not xs["train"] or not xs["val"]:
        raise ValueError("Subset latih atau val kosong")

    Xtr, ytr = np.stack(xs["train"]), np.asarray(ys["train"], dtype=np.int64)
    Xva, yva = np.stack(xs["val"]), np.asarray(ys["val"], dtype=np.int64)
    Xtr, Xva = data._normalisasi_latih(Xtr, Xva)
    return Xtr, ytr, Xva, yva
