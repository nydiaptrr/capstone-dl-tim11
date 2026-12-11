
"""Transformer encoder kecil untuk klasifikasi citra pintu 224x224."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data

NIM = Path(__file__).resolve().parent.name
JALUR = "trf"
JUMLAH_KELAS = 4
EPOCH = 8
BATCH = 16
LR = 3e-4
BATAS_DETIK = 18 * 60


def bangun_model():
    import torch
    from torch import nn

    class TransformerCitra(nn.Module):
        def __init__(self):
            super().__init__()
            dim = 64
            self.patch = nn.Conv2d(3, dim, kernel_size=16, stride=16)
            self.cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos = nn.Parameter(torch.zeros(1, 197, dim))
            lapis = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=4,
                dim_feedforward=128,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                lapis, num_layers=2, enable_nested_tensor=False
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(dim, JUMLAH_KELAS),
            )
            nn.init.trunc_normal_(self.pos, std=0.02)
            nn.init.trunc_normal_(self.cls, std=0.02)

        def forward(self, x):
            if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224):
                raise ValueError(
                    f"Masukan model harus [N,3,224,224], didapat {tuple(x.shape)}"
                )
            token = self.patch(x).flatten(2).transpose(1, 2)
            token = torch.cat(
                (self.cls.expand(x.shape[0], -1, -1), token), dim=1
            )
            token = self.encoder(token + self.pos)
            logits = self.head(self.norm(token[:, 0]))
            if logits.shape[1] != JUMLAH_KELAS:
                raise ValueError(
                    f"Keluaran harus memiliki {JUMLAH_KELAS} kelas"
                )
            return logits

    return TransformerCitra()


def augmentasi_ringan(x):
    import torch
    import torch.nn.functional as F

    n = x.shape[0]
    theta = torch.zeros((n, 2, 3), dtype=x.dtype, device=x.device)
    skala = torch.empty(n, dtype=x.dtype, device=x.device).uniform_(0.95, 1.05)
    theta[:, 0, 0] = skala
    theta[:, 1, 1] = skala
    theta[:, 0, 2].uniform_(-0.04, 0.04)
    theta[:, 1, 2].uniform_(-0.04, 0.04)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    hasil = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    terang = torch.empty((n, 1, 1, 1), dtype=x.dtype, device=x.device).uniform_(0.90, 1.10)
    bias = torch.empty((n, 1, 1, 1), dtype=x.dtype, device=x.device).uniform_(-0.03, 0.03)
    return (hasil * terang + bias).clamp_(0.0, 1.0)


def latih_dan_prediksi(seed: int, final: bool, pakai_augmentasi: bool = False):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    Xtr, ytr, Xva, yva, Xte, _ = data.muat(include_test=final)

    if Xtr.ndim != 4 or tuple(Xtr.shape[1:]) != (3, 224, 224):
        raise ValueError(f"Bentuk X latih tidak sesuai: {Xtr.shape}")
    if Xva.ndim != 4 or tuple(Xva.shape[1:]) != (3, 224, 224):
        raise ValueError(f"Bentuk X validasi tidak sesuai: {Xva.shape}")
    if not set(np.unique(ytr)).issubset(set(range(JUMLAH_KELAS))):
        raise ValueError("Label latih berada di luar rentang kelas")

    device = torch.device("cpu")
    model = bangun_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=1e-4
    )
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)

    train_set = TensorDataset(
        torch.from_numpy(np.asarray(Xtr, dtype=np.float32)),
        torch.from_numpy(np.asarray(ytr, dtype=np.int64)),
    )
    loader = DataLoader(
        train_set,
        batch_size=BATCH,
        shuffle=True,
        generator=generator,
    )
    x_val = torch.from_numpy(np.asarray(Xva, dtype=np.float32)).to(device)
    y_val = torch.from_numpy(np.asarray(yva, dtype=np.int64)).to(device)

    best_loss = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(EPOCH):
        model.train()

        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            xb = xb.to(device)

            if pakai_augmentasi:
                mentah = torch.from_numpy(
                    data.balik_normalisasi(xb.numpy())
                ).to(device)
                mentah = augmentasi_ringan(mentah)
                xb = torch.from_numpy(
                    data.normalisasi_pakai_latih(mentah.numpy())
                ).to(device)

            loss = loss_fn(model(xb), yb.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_val), y_val).item())

        print(
            f"epoch {epoch + 1}/{EPOCH} val_loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

        if time.time() - t0 > BATAS_DETIK:
            print(
                "Batas waktu tercapai; memakai checkpoint validasi terbaik.",
                flush=True,
            )
            break

    if best_state is None:
        raise RuntimeError("Pelatihan tidak menghasilkan checkpoint")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred_val = (
            model(x_val).argmax(dim=1).cpu().numpy().astype(np.int64)
        )
        pred_test = None

        if final and Xte is not None and len(Xte):
            x_test = torch.from_numpy(
                np.asarray(Xte, dtype=np.float32)
            ).to(device)
            pred_test = (
                model(x_test).argmax(dim=1).cpu().numpy().astype(np.int64)
            )

    return pred_val, pred_test, model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--simulasi", action="store_true")
    ap.add_argument("--ablation", choices=("C0", "C1", "J0", "J1"))
    ap.add_argument("--sprint2-final", action="store_true")
    ap.add_argument("--augmentasi", choices=("tidak", "ringan"))
    ap.add_argument("--jendela", choices=("sprint1", "bingkai_akhir"))
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--ekspor-bmin", action="store_true")
    args = ap.parse_args()

    if args.ablation and args.sprint2_final:
        ap.error("Pilih --ablation atau --sprint2-final, bukan keduanya")
    if args.ablation and (args.augmentasi is not None or args.jendela is not None):
        ap.error("--ablation sudah menentukan satu faktor")
    if args.final and (args.ablation or args.sprint2_final or args.ekspor_bmin):
        ap.error("Evaluasi test tidak digunakan untuk B-min")
    if args.simulasi and (args.ablation or args.sprint2_final or args.ekspor_bmin):
        ap.error("Mode simulasi tidak digunakan untuk B-min")
    if args.ekspor_bmin and (args.ablation or args.sprint2_final):
        ap.error("--ekspor-bmin memakai konfigurasi komparasi utama")
    if args.ekspor_bmin and (args.augmentasi is not None or args.jendela is not None):
        ap.error("--ekspor-bmin tidak menerima perubahan konfigurasi")

    folder_sprint2 = None
    pakai_augmentasi = False

    if args.ablation:
        folder_sprint2 = f"ablation_{args.ablation}"
        if args.ablation == "C1":
            pakai_augmentasi = True
            jendela = "sprint1"
        elif args.ablation == "J1":
            jendela = "bingkai_akhir"
        else:
            jendela = "sprint1"
    elif args.sprint2_final:
        folder_sprint2 = "final"
        pakai_augmentasi = args.augmentasi == "ringan"
        jendela = args.jendela or "sprint1"
    else:
        jendela = "sprint1"
        if args.augmentasi is not None or args.jendela is not None:
            ap.error("--augmentasi/--jendela hanya berlaku bersama --sprint2-final")

    if args.simulasi:
        os.environ["TIM11_DATA_MODE"] = "simulasi"
        os.environ["TIM11_DATA_MANIFEST"] = (
            "sesi_simulasi_tim11/MANIFEST.json"
        )
    elif folder_sprint2:
        os.environ["TIM11_DATA_WINDOW"] = jendela

    if folder_sprint2:
        print(
            f"SPRINT2: folder={folder_sprint2} "
            f"jendela={jendela} augmentasi={pakai_augmentasi}",
            flush=True,
        )

    t0 = time.time()
    pred_val, pred_test, model = latih_dan_prediksi(
        args.seed, args.final, pakai_augmentasi
    )
    durasi = time.time() - t0

    if args.simulasi:
        out = AKAR / "results" / NIM / "simulasi"
    elif folder_sprint2:
        out = (
            AKAR / "results" / NIM / "sprint2"
            / folder_sprint2 / f"seed_{args.seed}"
        )
    elif args.ekspor_bmin:
        out = AKAR / "results" / NIM / "bmin" / f"seed_{args.seed}"
    else:
        out = AKAR / "results" / NIM / f"seed_{args.seed}"

    out.mkdir(parents=True, exist_ok=True)

    if args.ekspor_bmin:
        path_model = out / "transformer_state.pt"
        if path_model.exists():
            raise FileExistsError(
                f"Checkpoint sudah ada dan tidak ditimpa: {path_model}"
            )
        import torch
        torch.save(model.state_dict(), path_model)
        print(f"Checkpoint tersimpan: {path_model}", flush=True)

    path_pred_val = out / "pred_val.npy"
    path_metrics = out / "metrics.json"

    if not args.simulasi and not folder_sprint2 and not args.ekspor_bmin:
        if path_pred_val.exists() or path_metrics.exists():
            raise FileExistsError(f"Hasil seed {args.seed} sudah ada: {out}")

    np.save(path_pred_val, pred_val)

    cmd = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(args.seed),
        "--pred-val",
        str(path_pred_val),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        args.perangkat,
        "--out",
        str(path_metrics),
    ]

    if pred_test is not None:
        path_pred_test = out / "pred_test.npy"
        np.save(path_pred_test, pred_test)
        cmd += ["--pred-test", str(path_pred_test)]

    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run(cmd, check=True, cwd=AKAR, env=env)


if __name__ == "__main__":
    main()
