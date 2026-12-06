"""Uji lonjakan: kapan gambar berubah paling besar relatif terhadap awal kondisi.

    python models/123450018/uji_lonjakan.py

Hanya memakai kondisi partisipan latih/val (P04 tidak dibaca). Membandingkan kondisi yang
pintunya beda dari kondisi sebelumnya dengan yang sama; lonjakan hanya di kelompok "beda"
menunjukkan kapan perubahan pintu muncul di kamera.
"""
from __future__ import annotations

import bisect
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

DARI, SAMPAI = -2.0, 6.0     # detik relatif terhadap t_mulai_host


def main() -> None:
    label = data._baca_csv(data.FOLDER_SESI / "label.csv")
    indeks = data._baca_csv(data.INDEKS_KAMERA)
    urut = sorted(label, key=lambda r: float(r["t_mulai_host"]))
    waktu = [float(r["t_host"]) for r in indeks]
    cache: dict[str, np.ndarray] = {}

    def citra(j: int) -> np.ndarray:
        nama = indeks[j]["berkas"]
        if nama not in cache:
            cache[nama] = data._baca_gambar(nama)
        return cache[nama]

    sel = {"beda": {}, "sama": {}}
    for k in range(1, len(urut)):
        r, sebelum = urut[k], urut[k - 1]
        if data.PARTISIPAN_UJI in (r["partisipan"], sebelum["partisipan"]):
            continue
        kel = "beda" if r["pintu"] != sebelum["pintu"] else "sama"
        t0 = float(r["t_mulai_host"])
        lo = bisect.bisect_left(waktu, t0 + DARI)
        hi = bisect.bisect_right(waktu, t0 + SAMPAI)
        for j in range(max(lo, 1), hi):
            if waktu[j] - waktu[j - 1] > 1.6:
                continue
            d = float(np.abs(citra(j) - citra(j - 1)).mean())
            rel = (waktu[j] + waktu[j - 1]) / 2 - t0
            sel[kel].setdefault(int(np.floor(rel)), []).append(d)

    print("detik_rel  beda(n)  rerata_beda  sama(n)  rerata_sama")
    for b in range(int(DARI), int(SAMPAI)):
        x, y = sel["beda"].get(b, []), sel["sama"].get(b, [])
        print(f"{b:>4}..{b + 1:<3} {len(x):>7} {np.mean(x) if x else float('nan'):>12.4f} "
              f"{len(y):>8} {np.mean(y) if y else float('nan'):>12.4f}")


if __name__ == "__main__":
    main()