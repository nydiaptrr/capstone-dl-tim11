
import argparse
import json
import time
from pathlib import Path

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from src.protokol import data as data_loader
from src.common import manifest, split


N_POHON = 300
FOLDER_HASIL = Path("results/122450079/baseline_hog")


def ekstrak_fitur(X):
    # Kembalikan citra ke RGB 0-1.
    X = data_loader.balik_normalisasi(X)
    X = np.clip(X.transpose(0, 2, 3, 1), 0, 1)

    seluruh_fitur = []

    for citra in X:
        # Histogram warna RGB (16 bin per kanal).
        fitur_hist = []

        for kanal in range(3):
            hist, _ = np.histogram(
                citra[:, :, kanal],
                bins=16,
                range=(0, 1)
            )
            hist = hist.astype(np.float32)
            hist /= max(hist.sum(), 1)
            fitur_hist.extend(hist)

        # Histogram of Oriented Gradients.
        grayscale = rgb2gray(citra)

        fitur_hog = hog(
            grayscale,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True
        )

        seluruh_fitur.append(
            np.concatenate([
                np.asarray(fitur_hist, dtype=np.float32),
                fitur_hog.astype(np.float32)
            ])
        )

    return np.asarray(seluruh_fitur, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="balanced"
    )
    parser.add_argument(
        "--run-name",
        required=True,
        help="Nama eksperimen untuk memisahkan hasil"
    )

    args = parser.parse_args()

    folder_hasil = (
        FOLDER_HASIL / args.run_name / f"seed_{args.seed}"
    )
    folder_hasil.mkdir(parents=True, exist_ok=True)

    print("Memuat data primer Tim 11...")
    X_train, y_train, X_val, y_val, _, _ = data_loader.muat()

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    print("\nEkstraksi Histogram warna + HOG...")
    awal = time.perf_counter()

    fitur_train = ekstrak_fitur(X_train)
    fitur_val = ekstrak_fitur(X_val)

    waktu_ekstraksi = time.perf_counter() - awal

    print("Fitur train:", fitur_train.shape)
    print("Fitur validation:", fitur_val.shape)

    bobot_kelas = (
        "balanced" if args.class_weight == "balanced" else None
    )

    print("\nMelatih Random Forest...")
    print("Seed:", args.seed)
    print("Class weight:", bobot_kelas)

    model = RandomForestClassifier(
        n_estimators=N_POHON,
        random_state=args.seed,
        class_weight=bobot_kelas,
        n_jobs=-1
    )

    awal_latih = time.perf_counter()
    model.fit(fitur_train, y_train)
    waktu_latih = time.perf_counter() - awal_latih

    print(f"Waktu pelatihan: {waktu_latih:.2f} detik")

    print("\nEvaluasi validation set...")
    pred_val = model.predict(fitur_val)

    acc = accuracy_score(y_val, pred_val)
    macro_f1 = f1_score(
        y_val,
        pred_val,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_val,
        pred_val,
        labels=[0, 1, 2, 3]
    )

    np.save(folder_hasil / "pred_val.npy", pred_val)

    np.savetxt(
        folder_hasil / "confusion_matrix.csv",
        cm,
        delimiter=",",
        fmt="%d"
    )

    hasil = {
        "metrik": {
            "val_acc": round(float(acc), 6),
            "val_macro_f1": round(float(macro_f1), 6)
        },
        "seed": args.seed,
        "data_hash": manifest.data_hash(
            f"split:{split.SEED_SPLIT}".encode()
        ),
        "perangkat": "cpu laptop",
        "model": "hog_color_random_forest",
        "class_weight": args.class_weight,
        "n_val": int(len(y_val)),
        "n_test": 0,
        "durasi_detik": round(
            float(waktu_ekstraksi + waktu_latih), 4
        )
    }

    with open(
        folder_hasil / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    print("\n===== HASIL BASELINE HOG + COLOR =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Metrics tersimpan:", folder_hasil / "metrics.json")


if __name__ == "__main__":
    main()
