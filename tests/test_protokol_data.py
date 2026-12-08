import csv

import numpy as np

from src.protokol import data


def _baris(no: int, partisipan: str, mulai: float) -> dict[str, str]:
    return {
        "no": str(no),
        "partisipan": partisipan,
        "pintu": "tutup",
        "t_mulai_host": str(mulai),
        "t_selesai_host": str(mulai + 3.0),
    }


def test_jendela_sebelum_dan_sesudah_koreksi():
    row = _baris(1, "P01", 100.0)
    assert data._rentang_label(row, "sebelum") == (101.0, 103.0)
    assert data._rentang_label(row, "sesudah") == (109.5, 112.5)


def test_pemasangan_frame_memakai_satu_sakelar_alignment():
    row = _baris(1, "P01", 100.0)
    frames = [
        {"berkas": "awal.jpg", "t_host": "101.5"},
        {"berkas": "koreksi.jpg", "t_host": "110.0"},
        {"berkas": "batas_akhir.jpg", "t_host": "112.5"},
    ]
    sebelum = data._pasangkan_frame([row], frames, "sebelum")
    sesudah = data._pasangkan_frame([row], frames, "sesudah")
    assert [item[1]["berkas"] for item in sebelum] == ["awal.jpg"]
    assert [item[1]["berkas"] for item in sesudah] == ["koreksi.jpg"]


def test_pemasangan_menolak_frame_yang_masuk_dua_kondisi():
    label = [_baris(1, "P01", 100.0), _baris(2, "P01", 101.0)]
    frame = [{"berkas": "tumpang-tindih.jpg", "t_host": "111.0"}]
    try:
        data._pasangkan_frame(label, frame, "sesudah")
    except ValueError as exc:
        assert "dua kondisi" in str(exc)
    else:
        raise AssertionError("Frame yang dipakai dua kondisi seharusnya ditolak")


def test_split_kondisi_tidak_bocor_dan_p04_tetap_uji():
    label = [
        _baris(i, peserta, i * 3.5)
        for peserta in ("P01", "P02", "P03", "P04")
        for i in range((int(peserta[-1]) - 1) * 16 + 1, int(peserta[-1]) * 16 + 1)
    ]
    id_latih, id_val, id_uji = data._bagi_kondisi(label)
    assert id_latih.isdisjoint(id_val)
    assert id_latih.isdisjoint(id_uji)
    assert id_val.isdisjoint(id_uji)
    assert id_latih | id_val | id_uji == {r["no"] for r in label}
    assert id_uji == {r["no"] for r in label if r["partisipan"] == "P04"}


def test_muat_default_tidak_membaca_gambar_p04(tmp_path, monkeypatch):
    label_rows = []
    frame_rows = []
    n = 0
    # Urutan blok arsip: P04 lebih dulu, lalu blok pengembangan P01–P03.
    for peserta in ("P04", "P01", "P02", "P03"):
        for ulangan in range(10):
            n += 1
            start = 1000.0 + (n - 1) * 3.5
            row = _baris(n, peserta, start)
            row.update({"lampu": "0", "ulangan": str(ulangan + 1)})
            label_rows.append(row)
            frame_rows.append({"berkas": f"f{n:03d}.jpg", "t_host": str(start + 1.5)})
            frame_rows.append({"berkas": f"g{n:03d}.jpg", "t_host": str(start + 10.0)})

    folder_sesi = tmp_path / "sesi"
    folder_sesi.mkdir()
    with (folder_sesi / "label.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=label_rows[0].keys())
        writer.writeheader()
        writer.writerows(label_rows)
    index = tmp_path / "kamera_index.csv"
    with index.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=frame_rows[0].keys())
        writer.writeheader()
        writer.writerows(frame_rows)

    monkeypatch.setattr(data, "FOLDER_SESI", folder_sesi)
    monkeypatch.setattr(data, "INDEKS_KAMERA", index)
    nama_dibaca = []

    def baca_gambar(nama):
        nama_dibaca.append(nama)
        return np.full((3, 224, 224), 0.5, np.float32)

    monkeypatch.setattr(data, "_baca_gambar", baca_gambar)
    monkeypatch.delenv("TIM11_DATA_MODE", raising=False)
    monkeypatch.setenv("TIM11_LABEL_ALIGNMENT", "sesudah")

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    assert len(Xtr) > 0 and len(ytr) > 0
    assert len(Xva) > 0 and len(yva) > 0
    assert Xte is None and yte is None
    berkas_p04 = {f"f{i:03d}.jpg" for i in range(1, 11)} | {f"g{i:03d}.jpg" for i in range(1, 11)}
    assert berkas_p04.isdisjoint(nama_dibaca)
