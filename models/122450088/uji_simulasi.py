import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run import Autoencoder, siapkan_citra

torch.manual_seed(1)
np.random.seed(1)

JUMLAH_TRAIN = 32
JUMLAH_VALIDASI = 8
JUMLAH_KELAS = 4
EPOCH = 3
UKURAN = 224
CHANNEL = 3

X_train = np.random.rand(JUMLAH_TRAIN, CHANNEL, UKURAN, UKURAN).astype(np.float32)
y_train = np.arange(JUMLAH_TRAIN) % JUMLAH_KELAS

X_val = np.random.rand(JUMLAH_VALIDASI, CHANNEL, UKURAN, UKURAN).astype(np.float32)

X_train = siapkan_citra(X_train)
X_val = siapkan_citra(X_val)
y_train = torch.tensor(y_train, dtype=torch.long)

model = Autoencoder(CHANNEL, JUMLAH_KELAS)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_ae = nn.MSELoss()
loss_cls = nn.CrossEntropyLoss()

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=8,
    shuffle=True
)

waktu_awal = time.time()

for epoch in range(EPOCH):
    model.train()
    total_loss = 0.0

    for citra, label in loader:
        optimizer.zero_grad()

        rekonstruksi, prediksi = model(citra)

        loss = loss_ae(rekonstruksi, citra) + loss_cls(prediksi, label)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCH}, "
        f"loss={total_loss / len(loader):.4f}"
    )

model.eval()

with torch.no_grad():
    rekonstruksi, prediksi = model(X_val)

hasil = {
    "status": "berhasil",
    "jenis": "uji_alur_simulasi_sintetis",
    "seed": 1,
    "input": list(X_val.shape),
    "rekonstruksi": list(rekonstruksi.shape),
    "output_klasifikasi": list(prediksi.shape),
    "durasi_detik": round(time.time() - waktu_awal, 2)
}

folder_output = Path(__file__).resolve().parent
(folder_output / "hasil_uji_simulasi.json").write_text(
    json.dumps(hasil, indent=2),
    encoding="utf-8"
)

print(json.dumps(hasil, indent=2))