
"""Menjalankan seluruh model dan menyusun tabel komparasi."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))

from src.common import manifest, split

NIM_MODEL = ["122450079", "122450088", "123450018", "123450029"]


def jalankan(perintah):
    print("\n$", " ".join(map(str, perintah)), flush=True)
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def baca_metrics(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validasi_hash(hasil, nama, hash_seharusnya):
    hash_hasil = hasil.get("data_hash")

    if not hash_hasil:
        raise RuntimeError(f"{nama}: data_hash tidak tersedia.")

    if hash_hasil != hash_seharusnya:
        raise RuntimeError(
            f"{nama}: data_hash berbeda.\n"
            f"Seharusnya: {hash_seharusnya}\n"
            f"Ditemukan : {hash_hasil}"
        )


def pastikan_hasil(perintah, path_metrics, nama, hash_seharusnya):
    if path_metrics.exists():
        hasil = baca_metrics(path_metrics)
        validasi_hash(hasil, nama, hash_seharusnya)
        print(f"Hasil valid sudah tersedia, dilewati: {nama}")
        return hasil

    jalankan(perintah)

    if not path_metrics.exists():
        raise RuntimeError(f"{nama}: metrics.json tidak terbentuk.")

    hasil = baca_metrics(path_metrics)
    validasi_hash(hasil, nama, hash_seharusnya)
    return hasil


def ambil_metrik(hasil, nama):
    if "metrik" not in hasil:
        raise RuntimeError(f"{nama}: bagian metrik tidak ditemukan.")

    return hasil["metrik"]


def ringkasan(daftar, kunci):
    nilai = [float(ambil_metrik(h, "hasil")[kunci]) for h in daftar]

    if len(nilai) < 2:
        raise RuntimeError(f"Jumlah hasil untuk {kunci} kurang dari dua seed.")

    return statistics.mean(nilai), statistics.stdev(nilai)


def format_rerata(daftar, kunci):
    mean, sd = ringkasan(daftar, kunci)
    return f"{mean:.4f} ± {sd:.4f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--hanya", nargs="*", default=None)
    parser.add_argument("--tanpa-baseline", action="store_true")
    args = parser.parse_args()

    hash_seharusnya = manifest.data_hash(
        f"split:{split.SEED_SPLIT}".encode()
    )

    print("Data hash yang digunakan:", hash_seharusnya)

    semua_hasil = {}

    if not args.tanpa_baseline:
        daftar = []

        for seed in args.seeds:
            path = AKAR / "results" / "baseline" / f"seed_{seed}" / "metrics.json"
            perintah = [
                sys.executable,
                "-m", "src.common.baseline",
                "--seed", str(seed)
            ]

            hasil = pastikan_hasil(
                perintah, path, f"Baseline MLP seed {seed}", hash_seharusnya
            )
            daftar.append(hasil)

        semua_hasil["baseline"] = {
            "nama": "MLP baseline",
            "hasil": daftar
        }

    anggota = [
        nim for nim in NIM_MODEL
        if (AKAR / "models" / nim / "run.py").exists()
        and (args.hanya is None or nim in args.hanya)
    ]

    for nim in anggota:
        daftar = []

        for seed in args.seeds:
            folder = AKAR / "results" / nim / f"seed_{seed}"
            path = folder / "metrics.json"

            perintah = [
                sys.executable,
                str(AKAR / "models" / nim / "run.py"),
                "--seed", str(seed)
            ]

            if args.final and seed == args.seeds[-1]:
                perintah.append("--final")

            hasil = pastikan_hasil(
                perintah, path, f"{nim} seed {seed}", hash_seharusnya
            )
            daftar.append(hasil)

        nama_model = daftar[-1].get("model", nim)

        semua_hasil[nim] = {
            "nama": nama_model,
            "hasil": daftar
        }

    hog_daftar = []
    hog_root = (
        AKAR / "results" / "122450079"
        / "baseline_hog" / "ablation_no_weight"
    )

    for seed in args.seeds:
        path = hog_root / f"seed_{seed}" / "metrics.json"

        if not path.exists():
            raise RuntimeError(f"Hasil HOG seed {seed} tidak ditemukan: {path}")

        hasil = baca_metrics(path)
        validasi_hash(hasil, f"HOG seed {seed}", hash_seharusnya)
        hog_daftar.append(hasil)

    semua_hasil["baseline_hog"] = {
        "nama": "HOG + Color Histogram RF",
        "hasil": hog_daftar
    }

    baris = [
        "# Hasil Komparasi Model",
        "",
        f"Data hash: `{hash_seharusnya}`",
        "",
        f"Seed yang digunakan: {', '.join(map(str, args.seeds))}",
        "",
        "| Model | Jumlah seed | Val Accuracy (mean ± SD) | Val Macro-F1 (mean ± SD) |",
        "|---|---:|---:|---:|"
    ]

    for identitas, data_model in semua_hasil.items():
        daftar = data_model["hasil"]

        baris.append(
            f"| {data_model['nama']} ({identitas}) "
            f"| {len(daftar)} "
            f"| {format_rerata(daftar, 'val_acc')} "
            f"| {format_rerata(daftar, 'val_macro_f1')} |"
        )

    baris.extend([
        "",
        "## Rincian hasil setiap seed",
        "",
        "| Model | Seed | Val Accuracy | Val Macro-F1 | Data hash |",
        "|---|---:|---:|---:|---|"
    ])

    for identitas, data_model in semua_hasil.items():
        for hasil in data_model["hasil"]:
            metrik = ambil_metrik(hasil, identitas)

            baris.append(
                f"| {data_model['nama']} ({identitas}) "
                f"| {hasil['seed']} "
                f"| {metrik['val_acc']:.4f} "
                f"| {metrik['val_macro_f1']:.4f} "
                f"| `{hasil['data_hash']}` |"
            )

    out = AKAR / "reports" / "hasil_komparasi.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(baris) + "\n", encoding="utf-8")

    print("\nTabel komparasi berhasil dibuat:", out)


if __name__ == "__main__":
    main()
