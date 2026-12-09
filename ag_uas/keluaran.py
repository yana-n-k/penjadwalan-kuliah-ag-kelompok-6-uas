"""Pembuatan tabel jadwal (hari x slot), ekspor CSV/Excel, dan grafik konvergensi."""
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluasi import KOMPONEN_KERAS, KOMPONEN_LUNAK, Bobot, rincian


def buat_tabel(m, S, R):
    nama_dosen = dict(zip(m.dosen_df["id"].astype(str), m.dosen_df["nama"]))
    hari_urut = m.hari_unik
    slot_urut = sorted(m.slot["slot_ke"].unique())
    sel, detail = {}, []
    for i in range(m.n):
        s, r = int(S[i]), int(R[i])
        h, k = m.slot.loc[s, "hari"], int(m.slot.loc[s, "slot_ke"])
        jam = f'{m.slot.loc[s, "jam_mulai"]}-{m.slot.loc[s, "jam_selesai"]}'
        kls = m.mk.loc[i]
        sel.setdefault((h, k), []).append(
            f'{kls["id"]} {kls["nama"]} ({kls["kelas"]})\n{m.ruang.loc[r, "nama"]}')
        detail.append({
            "id_mk": kls["id"], "mata_kuliah": kls["nama"], "kelas": kls["kelas"],
            "dosen": nama_dosen.get(str(kls["dosen_id"]), kls["dosen_id"]),
            "kelompok_mhs": kls["kelompok_mhs"], "jumlah_mhs": int(kls["jumlah_mhs"]),
            "hari": h, "slot_ke": k, "jam": jam,
            "ruang": m.ruang.loc[r, "nama"], "kapasitas_ruang": int(m.kap[r]),
        })
    baris = {}
    for k in slot_urut:
        c = m.slot[m.slot["slot_ke"] == k].iloc[0]
        baris[f'Slot {k} ({c["jam_mulai"]}-{c["jam_selesai"]})'] = {
            h: "\n\n".join(sel.get((h, k), [])) for h in hari_urut}
    grid = pd.DataFrame(baris).T
    grid.index.name = "Slot"
    detail = pd.DataFrame(detail)
    detail["_h"] = detail["hari"].map({h: n for n, h in enumerate(hari_urut)})
    detail = (detail.sort_values(["_h", "slot_ke", "ruang"]).drop(columns="_h")
              .reset_index(drop=True))
    return grid, detail


def tabel_validasi(m, S, R, bobot=None):
    r = rincian(m, S, R, bobot or Bobot())
    baris = []
    for k in KOMPONEN_KERAS:
        baris.append({"jenis": "KERAS", "kendala": k, "jumlah": r[k],
                      "status": "AMAN" if r[k] == 0 else "PELANGGARAN"})
    for k in KOMPONEN_LUNAK:
        baris.append({"jenis": "LUNAK", "kendala": k, "jumlah": r[k],
                      "status": "OPTIMAL" if r[k] == 0 else "PENALTI"})
    return pd.DataFrame(baris)


def ringkasan_runs(hasil_runs):
    return pd.DataFrame([{k: v for k, v in r.items()
                          if k not in ("S", "R", "riwayat")} for r in hasil_runs])


def pilih_terbaik(hasil_runs):
    return min(hasil_runs, key=lambda x: (x["hard"], x["skor"]))


def gambar_konvergensi(hasil_runs, terbaik, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for r in hasil_runs:
        ax[0].plot(r["riwayat"]["best_fit"], color="lightgray", lw=1)
        ax[1].plot(r["riwayat"]["best_skor"], color="lightgray", lw=1)
    ax[0].plot([], [], color="lightgray", label="Run lain")
    ax[0].plot(terbaik["riwayat"]["best_fit"], color="tab:blue", lw=2,
               label=f'Fitness terbaik (seed {terbaik["seed"]})')
    if terbaik["riwayat"]["avg_fit"]:
        ax[0].plot(terbaik["riwayat"]["avg_fit"], color="tab:orange", lw=1.3,
                   label="Rata-rata populasi")
    ax[0].set_title("Konvergensi fitness per generasi")
    ax[0].set_xlabel("Generasi")
    ax[0].set_ylabel("Fitness = 1/(1+biaya)")
    ax[0].grid(alpha=.3)
    ax[0].legend()
    ax[1].plot(terbaik["riwayat"]["best_skor"], color="tab:blue", lw=2)
    ax[1].set_yscale("log")
    ax[1].set_title("Biaya terbaik per generasi (skala log)")
    ax[1].set_xlabel("Generasi")
    ax[1].set_ylabel("Biaya (keras x100 + lunak)")
    ax[1].grid(alpha=.3, which="both")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def _excel(grid, detail, valid, ringkas):
    from openpyxl.styles import Alignment
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        grid.to_excel(w, sheet_name="Jadwal (hari x slot)")
        detail.to_excel(w, sheet_name="Detail", index=False)
        valid.to_excel(w, sheet_name="Validasi", index=False)
        if ringkas is not None:
            ringkas.to_excel(w, sheet_name="Ringkasan run", index=False)
        ws = w.sheets["Jadwal (hari x slot)"]
        ws.column_dimensions["A"].width = 26
        for kol in "BCDEF":
            ws.column_dimensions[kol].width = 44
        for baris in ws.iter_rows(min_row=2):
            ws.row_dimensions[baris[0].row].height = 190
            for c in baris:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    return buf.getvalue()


def excel_bytes(m, S, R, ringkas=None):
    grid, detail = buat_tabel(m, S, R)
    return _excel(grid, detail, tabel_validasi(m, S, R), ringkas)


def simpan_hasil(m, hasil_runs, folder_out):
    os.makedirs(folder_out, exist_ok=True)
    terbaik = pilih_terbaik(hasil_runs)
    S, R = terbaik["S"], terbaik["R"]
    grid, detail = buat_tabel(m, S, R)
    valid = tabel_validasi(m, S, R)
    ringkas = ringkasan_runs(hasil_runs)
    grid.to_csv(os.path.join(folder_out, "jadwal_terbaik_grid.csv"), encoding="utf-8-sig")
    detail.to_csv(os.path.join(folder_out, "jadwal_terbaik_detail.csv"),
                  index=False, encoding="utf-8-sig")
    valid.to_csv(os.path.join(folder_out, "validasi_pelanggaran.csv"),
                 index=False, encoding="utf-8-sig")
    ringkas.to_csv(os.path.join(folder_out, "ringkasan_run.csv"),
                   index=False, encoding="utf-8-sig")
    with open(os.path.join(folder_out, "jadwal_terbaik.xlsx"), "wb") as f:
        f.write(_excel(grid, detail, valid, ringkas))
    gambar_konvergensi(hasil_runs, terbaik, os.path.join(folder_out, "konvergensi.png"))
    return terbaik, grid, detail, valid, ringkas
