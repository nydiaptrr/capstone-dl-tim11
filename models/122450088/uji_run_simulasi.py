
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
FILE_RUN = Path(__file__).with_name("run.py")

spec = importlib.util.spec_from_file_location("model_ae", FILE_RUN)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

rng = np.random.default_rng(1)

Xtr = rng.normal(0, 1, (8, 3, 224, 224)).astype(np.float32)
ytr = np.array([0, 1, 2, 3, 0, 1, 2, 3])

Xva = rng.normal(0, 1, (4, 3, 224, 224)).astype(np.float32)
yva = np.array([0, 1, 2, 3])

Xte = rng.normal(0, 1, (4, 3, 224, 224)).astype(np.float32)

mod.data.muat = lambda: (Xtr, ytr, Xva, yva, Xte, None)

awal = time.time()

pred_val, pred_test = mod.latih_dan_prediksi(seed=1, final=True)

durasi = round(time.time() - awal, 2)

pred_val = np.asarray(pred_val).astype(int)
jumlah_kelas = 4

confusion = np.zeros((jumlah_kelas, jumlah_kelas), dtype=int)

for aktual, prediksi in zip(yva, pred_val):
    confusion[int(aktual), int(prediksi)] += 1

akurasi = np.trace(confusion) / len(yva)

precision_per_kelas = []
recall_per_kelas = []
f1_per_kelas = []

for i in range(jumlah_kelas):
    tp = confusion[i, i]
    fp = confusion[:, i].sum() - tp
    fn = confusion[i, :].sum() - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    precision_per_kelas.append(precision)
    recall_per_kelas.append(recall)
    f1_per_kelas.append(f1)

hasil = {
    "status": "berhasil",
    "jenis": "evaluasi_simulasi_sintetis",
    "seed": 1,
    "epoch": 20,
    "data": "sintetis",
    "jumlah_train": len(Xtr),
    "jumlah_validasi": len(Xva),
    "jumlah_test": len(Xte),
    "label_validasi": yva.tolist(),
    "prediksi_validasi": pred_val.tolist(),
    "accuracy": round(float(akurasi), 4),
    "macro_precision": round(float(np.mean(precision_per_kelas)), 4),
    "macro_recall": round(float(np.mean(recall_per_kelas)), 4),
    "macro_f1": round(float(np.mean(f1_per_kelas)), 4),
    "confusion_matrix": confusion.tolist(),
    "durasi_detik": durasi
}

output = Path(__file__).with_name("hasil_evaluasi_simulasi.json")
output.write_text(json.dumps(hasil, indent=2), encoding="utf-8")

print(json.dumps(hasil, indent=2))
