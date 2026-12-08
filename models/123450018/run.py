"""run.py CNN dari nol (Modul 05): klasifikasi 4 bukaan pintu kotak dari citra 224x224.

    python models/<nim>/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)
from muat_s2 import muat_s2  # noqa: E402

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"                                   # cnn | tl | rnn | trf | ae

# Hyperparameter awal (catat pencarian dan alasannya di catatan.md)
N_KELAS = 4
EPOCH = 8
BATCH = 32
LR = 1e-3
DROPOUT = 0.3
BATAS_DETIK = 18 * 60    # anggaran komputasi: <= 20 menit per run di CPU

AUGMENTASI = False
OFFSET_AWAL = 1.0
GESER = 0.0


def bangun_model(dropout: float):
    import torch.nn as nn

    def blok(c_in, c_out, stride=1, pool=True):
        lapisan = [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
                   nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        if pool:
            lapisan.append(nn.MaxPool2d(2))
        return lapisan

    return nn.Sequential(
        *blok(3, 16, stride=2),        # 224 -> 112 -> 56
        *blok(16, 32),                 # 56 -> 28
        *blok(32, 64),                 # 28 -> 14
        *blok(64, 128, pool=False),    # 14
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(128, N_KELAS),
    )


def statistik_kanal(X):
    """Rerata dan simpangan baku per kanal, dihitung dari DATA LATIH saja."""
    s = np.zeros(3, dtype=np.float64)
    s2 = np.zeros(3, dtype=np.float64)
    for i in range(0, len(X), 64):
        b = X[i:i + 64].astype(np.float64)
        s += b.sum(axis=(0, 2, 3))
        s2 += (b ** 2).sum(axis=(0, 2, 3))
    cnt = len(X) * X.shape[2] * X.shape[3]
    mean = s / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    return mean, std


def f1_makro(y, p, k=N_KELAS):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def latih_dan_prediksi(seed: int, final: bool, augmentasi: bool, offset_awal: float, lipat, geser: float, epoch: int = EPOCH):
    """Kembalikan (pred_val, pred_test|None, y_val, n_train)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    if offset_awal != 1.0 or lipat is not None or geser != 0.0:
        if final:
            raise SystemExit("--final tidak boleh dipakai dengan --offset-awal/--lipat/--geser")
        Xtr, ytr, Xva, yva = muat_s2(offset_awal, lipat, geser)
        Xte = None
    else:
        Xtr, ytr, Xva, yva, Xte, _ = data.muat(include_test=final)
    print(f"n_train={len(Xtr)} n_val={len(Xva)}", flush=True)

    mean, std = statistik_kanal(Xtr)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    def siap(X):
        return (torch.from_numpy(np.asarray(X, dtype=np.float32)) - mean_t) / std_t

    def geser_skala(xb):
        n = xb.shape[0]
        s = 1.0 + (torch.rand(n) - 0.5) * 0.2          # skala 0,9 - 1,1
        tx = (torch.rand(n) - 0.5) * 0.16               # geser maks 8% lebar
        ty = (torch.rand(n) - 0.5) * 0.16
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = s
        theta[:, 1, 1] = s
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, list(xb.shape), align_corners=False)
        xb = F.grid_sample(xb, grid, padding_mode="border", align_corners=False)
        return xb + (torch.rand(n, 1, 1, 1) - 0.5) * 0.4

    ytr_t = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    model = bangun_model(DROPOUT)
    opt = torch.optim.Adam(model.parameters(), lr=LR)   # TULIS alasan pilihan optimizer di catatan.md

    t0 = time.time()
    n = len(Xtr)
    for ep in range(epoch):
        model.train()
        urutan = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = urutan[i:i + BATCH]
            xb, yb = siap(Xtr[idx.numpy()]), ytr_t[idx]
            if augmentasi:
                xb = geser_skala(xb)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"epoch {ep + 1}/{epoch}  loss={total / n:.4f}", flush=True)
        if time.time() - t0 > BATAS_DETIK:
            print("Batas waktu tercapai, pelatihan dihentikan.", flush=True)
            break

    def prediksi(X):
        model.eval()
        hasil = []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                hasil.append(model(siap(X[i:i + 64])).argmax(1).numpy())
        return np.concatenate(hasil).astype(np.int64)

    pred_val = prediksi(Xva)
    pred_test = prediksi(Xte) if final and Xte is not None and len(Xte) > 0 else None
    return pred_val, pred_test, np.asarray(yva, dtype=np.int64), n


def simpan_ablasi(nama, seed, pred, y, info):
    mat = np.zeros((N_KELAS, N_KELAS), dtype=int)
    for t, p in zip(y, pred):
        mat[t, p] += 1
    hasil = {
        "nama": nama, "seed": seed, **info, "n_val": int(len(y)),
        "f1_makro": round(f1_makro(y, pred), 6),
        "akurasi": round(float((y == pred).mean()), 6),
        "galat_tingkat": round(float(np.abs(y - pred).mean()), 4),
        "matriks_baris_benar_kolom_prediksi": mat.tolist(),
    }
    folder = AKAR / "results" / NIM / "ablasi"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{nama}_seed{seed}.json").write_text(json.dumps(hasil, indent=2), encoding="utf-8")
    print(json.dumps(hasil), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--augmentasi", action=argparse.BooleanOptionalAction, default=AUGMENTASI)
    ap.add_argument("--offset-awal", type=float, default=OFFSET_AWAL)
    ap.add_argument("--geser", type=float, default=GESER, help="detik: label dipakai untuk frame t-geser")
    ap.add_argument("--epoch", type=int, default=EPOCH)
    ap.add_argument("--lipat", default=None, help="P01/P02/P03: partisipan itu jadi val")
    ap.add_argument("--nama", default=None, help="simpan sebagai ablation, metrics.json tidak disentuh")
    a = ap.parse_args()
    if a.lipat and not a.nama:
        ap.error("--lipat harus diberi --nama")
    if a.nama and a.final:
        ap.error("--nama tidak boleh dipakai bersama --final")

    t0 = time.time()
    pred_val, pred_test, yva, n_train = latih_dan_prediksi(
        a.seed, a.final, a.augmentasi, a.offset_awal, a.lipat, a.geser, a.epoch)
    durasi = time.time() - t0

    if a.nama:
        simpan_ablasi(a.nama, a.seed, pred_val, yva, {
            "augmentasi": bool(a.augmentasi), "offset_awal": a.offset_awal,
            "geser": a.geser, "epoch": a.epoch, "lipat": a.lipat, "n_train": int(n_train), "durasi_detik": round(durasi, 1)})
        return

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
