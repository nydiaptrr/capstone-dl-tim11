
"""Ablation Transfer Learning ResNet18 - Sprint 2."""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data

NIM = Path(__file__).resolve().parent.name

EPOCHS = 20
BATCH_FROZEN = 128
BATCH_FINETUNE = 32
LR_HEAD = 1e-3
LR_LAYER4 = 1e-4

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

KONFIGURASI = {
    "A0_frozen_wd0": ("frozen", 0.0),
    "A1_layer4_wd0": ("layer4", 0.0),
    "B0_frozen_wd1e-4": ("frozen", 1e-4),
    "B1_layer4_wd1e-4": ("layer4", 1e-4),
}


def atur_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ke_nchw(X):
    """Samakan bentuk data dengan run.py."""
    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 3:
        X = X[:, None, :, :]
    elif X.ndim == 4 and X.shape[-1] in (1, 3):
        X = X.transpose(0, 3, 1, 2)

    if X.ndim != 4:
        raise ValueError(f"Bentuk data tidak dikenali: {X.shape}")

    return X


def siapkan_batch(xb, torch):
    mean = torch.tensor(
        MEAN, dtype=xb.dtype, device=xb.device
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        STD, dtype=xb.dtype, device=xb.device
    ).view(1, 3, 1, 1)

    return (xb - mean) / std


def muat_data():
    Xtr, ytr, Xva, yva, _, _ = data.muat()

    Xtr = data.balik_normalisasi(Xtr)
    Xva = data.balik_normalisasi(Xva)

    Xtr = ke_nchw(Xtr)
    Xva = ke_nchw(Xva)

    if Xtr.shape[1] != 3 or Xva.shape[1] != 3:
        raise ValueError(
            f"ResNet18 membutuhkan 3 channel. "
            f"Train={Xtr.shape}, validation={Xva.shape}"
        )

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    return Xtr, ytr, Xva, yva


def bangun_model(torch, jenis, jumlah_kelas):
    from torchvision import models

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    if jenis == "layer4":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

    model.fc = torch.nn.Linear(512, jumlah_kelas)

    return model


def ekstrak_fitur(model, X, torch):
    fitur = []
    model.eval()

    with torch.no_grad():
        for i in range(0, len(X), 32):
            xb = torch.from_numpy(X[i:i + 32])
            xb = siapkan_batch(xb, torch)
            fitur.append(model(xb).cpu())

    return torch.cat(fitur, dim=0)


def latih_frozen(model, Xtr, ytr, Xva, kelas, wd, torch):
    model.fc = torch.nn.Identity()

    fitur_tr = ekstrak_fitur(model, Xtr, torch)
    fitur_va = ekstrak_fitur(model, Xva, torch)

    head = torch.nn.Linear(512, len(kelas))
    target = torch.from_numpy(
        np.searchsorted(kelas, ytr)
    ).long()

    optimizer = torch.optim.Adam(
        head.parameters(),
        lr=LR_HEAD,
        weight_decay=wd,
    )

    for epoch in range(EPOCHS):
        head.train()
        urutan = torch.randperm(len(fitur_tr))
        total_loss = 0.0

        for i in range(0, len(fitur_tr), BATCH_FROZEN):
            idx = urutan[i:i + BATCH_FROZEN]

            optimizer.zero_grad()
            output = head(fitur_tr[idx])
            loss = torch.nn.functional.cross_entropy(
                output, target[idx]
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"- Loss: {total_loss:.4f}"
        )

    head.eval()
    with torch.no_grad():
        pred = head(fitur_va).argmax(dim=1).numpy()

    return kelas[pred]


def latih_layer4(model, Xtr, ytr, Xva, kelas, wd, torch, seed):
    from torch.utils.data import DataLoader, TensorDataset

    target = np.searchsorted(kelas, ytr)

    dataset = TensorDataset(
        torch.from_numpy(Xtr),
        torch.from_numpy(target).long(),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_FINETUNE,
        shuffle=True,
        generator=generator,
    )

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.layer4.parameters(),
                "lr": LR_LAYER4,
                "weight_decay": 0.0,
            },
            {
                "params": model.fc.parameters(),
                "lr": LR_HEAD,
                "weight_decay": wd,
            },
        ]
    )

    for epoch in range(EPOCHS):
        model.train()

        # Statistik BatchNorm backbone tidak diperbarui.
        for module in model.modules():
            if isinstance(
                module,
                torch.nn.modules.batchnorm._BatchNorm
            ):
                module.eval()

        total_loss = 0.0

        for xb, yb in loader:
            xb = siapkan_batch(xb, torch)

            optimizer.zero_grad()
            output = model(xb)
            loss = torch.nn.functional.cross_entropy(
                output, yb
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"- Loss: {total_loss:.4f}"
        )

    model.eval()
    prediksi = []

    with torch.no_grad():
        for i in range(0, len(Xva), 32):
            xb = torch.from_numpy(Xva[i:i + 32])
            xb = siapkan_batch(xb, torch)
            output = model(xb)
            prediksi.extend(
                output.argmax(dim=1).cpu().numpy()
            )

    return kelas[np.asarray(prediksi)]


def jalankan(nama, seed, output_tag=None):
    import torch

    jenis, wd = KONFIGURASI[nama]
    atur_seed(seed, torch)

    if output_tag:
        folder = AKAR / "results" / NIM / output_tag / f"seed_{seed}"
    else:
        folder = AKAR / "results" / NIM / "ablation" / nama

    path_pred = folder / "pred_val.npy"
    path_metrics = folder / "metrics.json"

    if path_pred.exists() or path_metrics.exists():
        raise FileExistsError(
            f"Hasil {nama} sudah ada. Periksa folder: {folder}"
        )

    folder.mkdir(parents=True, exist_ok=True)

    mulai = time.time()

    Xtr, ytr, Xva, _ = muat_data()
    kelas = np.unique(ytr)

    model = bangun_model(torch, jenis, len(kelas))

    print(f"\nEksperimen: {nama}")
    print("Train:", Xtr.shape)
    print("Validation:", Xva.shape)
    print("Weight decay head:", wd)

    if jenis == "frozen":
        pred = latih_frozen(
            model, Xtr, ytr, Xva, kelas, wd, torch
        )
    else:
        pred = latih_layer4(
            model, Xtr, ytr, Xva, kelas, wd, torch, seed
        )

    durasi = time.time() - mulai
    np.save(path_pred, pred)

    perintah = [
        sys.executable,
        "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", "tl",
        "--seed", str(seed),
        "--pred-val", str(path_pred),
        "--durasi", f"{durasi:.2f}",
        "--perangkat", "cpu laptop",
        "--out", str(path_metrics),
    ]

    subprocess.run(perintah, check=True, cwd=AKAR)

    print(f"Hasil disimpan: {path_metrics}")
    print(f"Durasi: {durasi:.2f} detik")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-tag", type=str, default=None)
    parser.add_argument(
        "--experiment",
        choices=["all", *KONFIGURASI.keys()],
        default="all",
    )
    args = parser.parse_args()

    daftar = (
        list(KONFIGURASI)
        if args.experiment == "all"
        else [args.experiment]
    )

    for nama in daftar:
        jalankan(nama, args.seed, args.output_tag)


if __name__ == "__main__":
    main()
