
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parents[2]
os.environ["TIM11_DATA_WINDOW"] = "sprint1"

import sys
sys.path.insert(0, str(AKAR))

from src.protokol import data

MODEL = AKAR / "results" / "123450029" / "bmin" / "seed_3" / "transformer.onnx"

Xtr, ytr, Xva, yva, Xte, yte = data.muat(include_test=False)
Xva = np.asarray(Xva, dtype=np.float32)

session = ort.InferenceSession(
    str(MODEL),
    providers=["CPUExecutionProvider"],
)

nama_input = session.get_inputs()[0].name
nama_output = session.get_outputs()[0].name

for i in range(20):
    session.run([nama_output], {nama_input: Xva[i:i+1]})

waktu = []

for i in range(len(Xva)):
    citra = Xva[i:i+1]
    mulai = time.perf_counter()
    session.run([nama_output], {nama_input: citra})
    selesai = time.perf_counter()
    waktu.append((selesai - mulai) * 1000)

logits = session.run(
    [nama_output],
    {nama_input: Xva[:5]},
)[0]

prediksi = logits.argmax(axis=1)

print("Jumlah data validasi:", len(Xva))
print("Latensi rata-rata:", round(float(np.mean(waktu)), 3), "ms/gambar")
print("Latensi median:", round(float(np.median(waktu)), 3), "ms/gambar")
print("Latensi maksimum:", round(float(np.max(waktu)), 3), "ms")
print("Ukuran ONNX:", round(MODEL.stat().st_size / 1024, 2), "KB")
print("\nContoh prediksi validasi:")
for i in range(min(5, len(yva))):
    print(
        f"Data {i+1}: label={int(yva[i])}, "
        f"prediksi={int(prediksi[i])}"
    )
