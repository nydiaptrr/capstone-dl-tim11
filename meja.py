
import argparse
import csv
import itertools
import random
from pathlib import Path

import yaml


def jalankan_simulasi(file_yaml):
    file_yaml = Path(file_yaml)

    if not file_yaml.exists():
        raise FileNotFoundError(f"File YAML tidak ditemukan: {file_yaml}")

    with open(file_yaml, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    faktor = config["faktor"]

    partisipan = faktor["partisipan"]["taraf"]
    pintu = faktor["pintu"]["taraf"]
    lampu = faktor["lampu"]
    ulangan = int(config["ulangan"])

    kombinasi = list(itertools.product(partisipan, pintu, lampu))

    kondisi = []

    for peserta, bukaan, intensitas in kombinasi:
        for pengulangan in range(1, ulangan + 1):
            kondisi.append({
                "partisipan": peserta,
                "pintu": bukaan,
                "lampu": intensitas,
                "pengulangan": pengulangan
            })

    seed = int(config["seed"])
    random.Random(seed).shuffle(kondisi)

    for nomor, item in enumerate(kondisi, start=1):
        item["id_kondisi"] = nomor

    jumlah = len(kondisi)

    output = Path("sesi_simulasi_tim11")
    output.mkdir(parents=True, exist_ok=True)

    file_csv = output / "kondisi_simulasi.csv"

    with open(file_csv, "w", newline="", encoding="utf-8") as file:
        kolom = [
            "id_kondisi",
            "partisipan",
            "pintu",
            "lampu",
            "pengulangan"
        ]

        writer = csv.DictWriter(file, fieldnames=kolom)
        writer.writeheader()
        writer.writerows(kondisi)

    print("SIMULASI EKSPERIMEN TIM 11")
    print("==========================")
    print(f"Judul       : {config['judul']}")
    print(f"Partisipan  : {len(partisipan)}")
    print(f"Kondisi pintu: {len(pintu)}")
    print(f"Kondisi lampu: {len(lampu)}")
    print(f"Pengulangan : {ulangan}")
    print("--------------------------")
    print(f"Jumlah kondisi: {jumlah}")
    print(f"Hasil disimpan: {file_csv}")

    if jumlah == 256:
        print("STATUS: SESUAI, 256 KONDISI BERHASIL DIBUAT")
    else:
        print("STATUS: JUMLAH KONDISI TIDAK SESUAI")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulasi",
        choices=["jalankan"],
        required=True
    )
    parser.add_argument("file_yaml")

    args = parser.parse_args()

    if args.simulasi == "jalankan":
        jalankan_simulasi(args.file_yaml)


if __name__ == "__main__":
    main()
