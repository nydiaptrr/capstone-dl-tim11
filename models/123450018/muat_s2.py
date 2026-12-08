"""Pemuat data untuk ablation Sprint 2."""
from __future__ import annotations

import bisect

import numpy as np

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

    urut = sorted(label, key=lambda r: float(r["t_mulai_host"]))
    mulai = [float(r["t_mulai_host"]) for r in urut]
    akhir = [float(r["t_selesai_host"]) for r in urut]
    xs = {"train": [], "val": []}
    ys = {"train": [], "val": []}
    ada = set()

    for fr in indeks:
        t = float(fr["t_host"]) - geser
        i = bisect.bisect_right(mulai, t) - 1
        if i < 0:
            continue
        r = urut[i]
        if r["no"] not in id_dev:
            continue
        if not (mulai[i] + offset_awal <= t < akhir[i]):
            continue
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