"""Sidik data (``data_hash``) dari berkas yang tercantum di ``data/MANIFEST.json`` (milik starter).

Bentuk MANIFEST.json (diisi Penjaga Data pada Sprint 0)::

    {"sumber": "https://…",            # tautan dataset dari kartu Kasus tim
     "berkas": ["data/latih.csv", "data/uji.csv"],
     "catatan": "versi 2026-10, 12.340 baris"}

``data_hash`` = sha256 atas isi semua berkas (urut nama) + parameter split, dipotong 32 hex.
Semua anggota tim menghasilkan nilai yang sama bila datanya sama.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

AKAR = Path(__file__).resolve().parents[2]
MANIFEST = AKAR / "data" / "MANIFEST.json"


def _jalur_manifest() -> Path:
    """Pilih manifest alternatif hanya bila run eksplisit meminta mode simulasi."""
    pilihan = os.environ.get("TIM11_DATA_MANIFEST")
    if not pilihan:
        return MANIFEST
    path = Path(pilihan)
    return path if path.is_absolute() else AKAR / path


def baca() -> dict:
    path = _jalur_manifest()
    if not path.exists():
        raise FileNotFoundError(f"Berkas manifest tidak ditemukan: {path}")
    m = json.loads(path.read_text("utf-8"))
    if not isinstance(m.get("berkas"), list) or not m["berkas"]:
        raise ValueError("MANIFEST.json: 'berkas' wajib daftar jalur berkas data.")
    return m


def data_hash(tambahan: bytes = b"") -> str:
    m = baca()
    h = hashlib.sha256()
    for nama in sorted(m["berkas"]):
        p = AKAR / nama
        if not p.exists():
            raise FileNotFoundError(f"berkas data {nama} tidak ada; unduh dari {m.get('sumber', '?')}")
        h.update(nama.encode("utf-8"))
        with p.open("rb") as f:
            for potongan in iter(lambda: f.read(1 << 20), b""):
                h.update(potongan)
    h.update(tambahan)
    return h.hexdigest()[:32]
