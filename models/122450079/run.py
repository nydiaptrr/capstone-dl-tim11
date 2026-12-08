
"""Final Transfer Learning ResNet18 - fine-tuning layer4."""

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
JALUR = "tl"

EPOCHS = 20
BATCH_SIZE = 32
LR_HEAD = 1e-3
LR_LAYER4 = 1e-4

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def atur_seed(seed, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ke_nchw(X):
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
    Xtr, ytr, Xva, _, _, _ = data.muat()

    Xtr = ke_nchw(data.balik_normalisasi(Xtr))
    Xva = ke_nchw(data.balik_normalisasi(Xva))

    if Xtr.shape[1] != 3 or Xva.shape[1] != 3:
        raise ValueError(
            f"ResNet18 membutuhkan 3 channel. "
            f"Train={Xtr.shape}, validation={Xva.shape}"
        )

    ytr = np.asarray(ytr, dtype=np.int64).ravel()

    return Xtr, ytr, Xva


def bangun_model(torch, jumlah_kelas):
    from torchvision import models

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = torch.nn.Linear(512, jumlah_kelas)

    return model


def latih_dan_prediksi(seed):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    atur_seed(seed, torch)

    Xtr, ytr, Xva = muat_data()
    kelas = np.unique(ytr)
    target = np.searchsorted(kelas, ytr)

    print("Train:", Xtr.shape)
    print("Validation:", Xva.shape)

    model = bangun_model(torch, len(kelas))

    dataset = TensorDataset(
        torch.from_numpy(Xtr),
        torch.from_numpy(target).long(),
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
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
                "weight_decay": 0.0,
            },
        ]
    )

    for epoch in range(EPOCHS):
        model.train()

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
            loss = torch.nn.functional.cross_entropy(output, yb)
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
        for i in range(0, len(Xva), BATCH_SIZE):
            xb = torch.from_numpy(Xva[i:i + BATCH_SIZE])
            xb = siapkan_batch(xb, torch)
            output = model(xb)
            prediksi.extend(
                output.argmax(dim=1).cpu().numpy()
            )

    return kelas[np.asarray(prediksi)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--perangkat", default="cpu laptop")
    args = parser.parse_args()

    output = AKAR / "results" / NIM
    output.mkdir(parents=True, exist_ok=True)

    path_prediksi = output / "pred_val.npy"
    path_metrics = output / "metrics.json"

    if path_prediksi.exists() or path_metrics.exists():
        raise FileExistsError(
            f"Hasil sudah ada. Periksa folder: {output}"
        )

    mulai = time.time()
    pred_val = latih_dan_prediksi(args.seed)
    durasi = time.time() - mulai

    np.save(path_prediksi, pred_val)

    perintah = [
        sys.executable,
        "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(args.seed),
        "--pred-val", str(path_prediksi),
        "--durasi", f"{durasi:.2f}",
        "--perangkat", args.perangkat,
        "--out", str(path_metrics),
    ]

    subprocess.run(perintah, check=True, cwd=AKAR)

    print(f"Hasil tersimpan di: {path_metrics}")
    print(f"Durasi: {durasi:.2f} detik")


if __name__ == "__main__":
    main()
