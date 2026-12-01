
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

hasil = {
    "status": "berhasil",
    "jenis": "uji_pipeline_run_sintetis",
    "seed": 1,
    "epoch": 20,
    "data": "sintetis",
    "jumlah_train": len(Xtr),
    "jumlah_validasi": len(Xva),
    "jumlah_test": len(Xte),
    "bentuk_prediksi_validasi": list(pred_val.shape),
    "bentuk_prediksi_test": list(pred_test.shape),
    "durasi_detik": durasi
}

output = Path(__file__).with_name("hasil_uji_run_simulasi.json")
output.write_text(json.dumps(hasil, indent=2), encoding="utf-8")

print(json.dumps(hasil, indent=2))
