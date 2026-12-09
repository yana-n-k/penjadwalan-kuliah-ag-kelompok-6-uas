"""Skrip eksperimen yang dapat direproduksi (seed tetap) untuk laporan UAS.

Mode:
  tuning  : eksperimen terkontrol satu-faktor-per-waktu (ukuran populasi, pc, pm, seleksi, crossover)
  grid    : faktorial penuh populasi x pc x pm x seleksi (lebih lama)
  ablasi  : kontribusi tiap pengembangan (adaptif, repair, imigran, pencarian lokal)
  final   : AG terbaik (30 run) vs AG-UTS, Hill Climbing, Simulated Annealing, Greedy + uji statistik
  semua   : tuning -> pilih konfigurasi terbaik -> ablasi -> final

Contoh:
  python eksperimen.py --mode semua                      # skenario penuh (lama, +- 30-40 menit 1 core)
  python eksperimen.py --mode semua --cepat              # versi ringkas untuk uji coba
  python eksperimen.py --mode final --proses 4 --runs-final 30
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ag_uas import Bobot, Konfigurasi, Masalah, jalankan_ga
from ag_uas import pembanding as pb

KOLOM = ["metode", "konfigurasi", "seed", "skor", "hard", "soft", "jeda", "preferensi_dosen",
         "dpna_minor", "valid", "generasi_valid_pertama", "evaluasi", "waktu_detik"]
_M = None
_CACHE_FILE = None
_CACHE = {}
_BATAS = 0.0          # batas waktu (detik) per pemanggilan; 0 = tanpa batas
_T0 = time.time()


class Berhenti(Exception):
    """Batas waktu tercapai; progres sudah tersimpan, jalankan ulang untuk melanjutkan."""


# ------------------------------------------------------------------ pekerja (aman untuk multiprocessing)
def _init(folder):
    global _M
    _M = Masalah.dari_folder(folder, verbose=False)


def _kerja(tugas):
    jenis, nama, seed, param, simpan_riwayat = tugas
    if jenis == "ga":
        cfg = Konfigurasi(**{**param, "bobot": Bobot(**param["bobot"])}) if "bobot" in param \
            else Konfigurasi(**param)
        r = jalankan_ga(_M, seed, cfg)
    elif jenis == "ag_uts":
        r = pb.ag_uts(_M, seed, **param)
    elif jenis == "hc":
        r = pb.hill_climbing(_M, seed, **param)
    elif jenis == "sa":
        r = pb.simulated_annealing(_M, seed, **param)
    elif jenis == "greedy":
        r = pb.greedy(_M, seed)
    else:
        raise ValueError(jenis)
    baris = {k: r.get(k) for k in KOLOM if k in r}
    baris["metode"] = r["metode"]
    baris["konfigurasi"] = nama
    baris["seed"] = seed
    if simpan_riwayat:
        baris["_riwayat"] = r["riwayat"]["best_skor"]
    return baris


def _kunci(t):
    return json.dumps([t[0], t[1], t[2], t[3], bool(t[4])], sort_keys=True, default=str)


def _muat_cache(path):
    global _CACHE_FILE, _CACHE
    _CACHE_FILE, _CACHE = path, {}
    if os.path.exists(path):
        with open(path) as f:
            for baris in f:
                try:
                    k, v = json.loads(baris)
                    _CACHE[k] = v
                except ValueError:
                    pass          # baris terpotong saat proses dihentikan


def _simpan(k, hasil):
    _CACHE[k] = hasil
    if _CACHE_FILE:
        with open(_CACHE_FILE, "a") as f:
            f.write(json.dumps([k, hasil], default=str) + "\n")


def _cek_batas():
    if _BATAS and time.time() - _T0 > _BATAS:
        raise Berhenti()


def _jalankan(tugas, folder, proses):
    """Jalankan tugas; hasil yang sudah ada di cache dilewati (bisa dilanjutkan bila terputus)."""
    hasil = [None] * len(tugas)
    sisa = []
    for i, t in enumerate(tugas):
        k = _kunci(t)
        if k in _CACHE:
            hasil[i] = _CACHE[k]
        else:
            sisa.append(i)
    if sisa:
        if proses <= 1:
            _init(folder)
            for i in sisa:
                _cek_batas()
                hasil[i] = _kerja(tugas[i])
                _simpan(_kunci(tugas[i]), hasil[i])
        else:
            pool = mp.Pool(proses, initializer=_init, initargs=(folder,))
            try:
                for i, r in zip(sisa, pool.imap(_kerja, [tugas[i] for i in sisa], chunksize=1)):
                    hasil[i] = r
                    _simpan(_kunci(tugas[i]), r)
                    _cek_batas()
            finally:
                pool.terminate()
    return hasil


# ------------------------------------------------------------------ util
def _cfg_dict(cfg):
    d = cfg.dict()
    return d


def _nama(perubahan):
    return ", ".join(f"{k}={v}" for k, v in perubahan.items()) or "default"


def _ringkas(df, by):
    g = df.groupby(by)
    out = g.agg(biaya_rata=("skor", "mean"), biaya_sd=("skor", "std"), biaya_min=("skor", "min"),
                soft_rata=("soft", "mean"), valid_persen=("valid", lambda x: 100 * x.mean()),
                gen_valid_rata=("generasi_valid_pertama", "mean"),
                evaluasi_rata=("evaluasi", "mean"), waktu_rata=("waktu_detik", "mean"),
                n_run=("seed", "count")).reset_index()
    return out.sort_values(["valid_persen", "biaya_rata"], ascending=[False, True])


# ------------------------------------------------------------------ mode: tuning / grid / ablasi
def eksperimen_tuning(a, dasar):
    faktor = {"pop": [50, 100, 200], "pc": [0.6, 0.8, 0.9], "pm": [0.01, 0.05, 0.1],
              "seleksi": ["roulette", "turnamen"], "crossover": ["satu_titik", "uniform", "domain"]}
    varian = [{}]
    for k, nilai in faktor.items():
        for v in nilai:
            if v != getattr(dasar, k):
                varian.append({k: v})
    return _tugas_varian(a, dasar, varian, a.runs_tuning)


def eksperimen_grid(a, dasar):
    varian = [dict(zip(("pop", "pc", "pm", "seleksi"), c))
              for c in itertools.product([50, 100, 200], [0.6, 0.8, 0.9],
                                         [0.01, 0.05, 0.1], ["roulette", "turnamen"])]
    return _tugas_varian(a, dasar, varian, a.runs_tuning)


def eksperimen_ablasi(a, dasar):
    varian = [{}, {"adaptif": False}, {"repair_prob": 0.0, "repair_elit": False},
              {"imigran": 0.0}, {"lokal": False},
              {"adaptif": False, "repair_prob": 0.0, "repair_elit": False,
               "imigran": 0.0, "lokal": False}]
    nama = ["AG lengkap", "tanpa mutasi adaptif", "tanpa repair", "tanpa random immigrants",
            "tanpa pencarian lokal", "tanpa semua pengembangan"]
    return _tugas_varian(a, dasar, varian, a.runs_tuning, nama)


def _tugas_varian(a, dasar, varian, runs, nama=None):
    tugas = []
    for idx, v in enumerate(varian):
        cfg = dasar.salin(**v)
        label = nama[idx] if nama else _nama(v)
        for s in range(runs):
            tugas.append(("ga", label, 1000 + s, _cfg_dict(cfg), False))
    df = pd.DataFrame(_jalankan(tugas, a.data, a.proses))
    return df, varian


# ------------------------------------------------------------------ mode: final
def uji_statistik(df, acuan):
    x = df[df.metode == acuan]["skor"].to_numpy()
    baris = []
    for metode in df.metode.unique():
        if metode == acuan:
            continue
        y = df[df.metode == metode]["skor"].to_numpy()
        if np.allclose(x, x[0]) and np.allclose(y, y[0]) and np.isclose(x[0], y[0]):
            t_p = u_p = 1.0
        else:
            t_p = float(stats.ttest_ind(x, y, equal_var=False).pvalue)
            try:
                u_p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
            except ValueError:
                u_p = 1.0
        baris.append({"pembanding": metode, "rata_pembanding": y.mean(), "rata_acuan": x.mean(),
                      "selisih": y.mean() - x.mean(), "p_welch_t": t_p, "p_mann_whitney": u_p,
                      "signifikan_5persen": (t_p < 0.05) and (u_p < 0.05)})
    return pd.DataFrame(baris)


def eksperimen_final(a, cfg):
    tugas = [("ga", "AG terbaik", 2000 + s, _cfg_dict(cfg), True) for s in range(a.runs_final)]
    ag = _jalankan(tugas, a.data, a.proses)
    anggaran = int(np.mean([r["evaluasi"] for r in ag]))
    print(f"Anggaran evaluasi fitness per run (rata-rata AG): {anggaran}")
    lain = []
    for s in range(a.runs_final):
        seed = 2000 + s
        lain.append(("ag_uts", "AG versi UTS", seed,
                     dict(pop=cfg.pop, gen=cfg.gen, pc=cfg.pc, pm=cfg.pm), True))
        lain.append(("hc", "Hill Climbing", seed, dict(n_eval=anggaran), True))
        lain.append(("sa", "Simulated Annealing", seed, dict(n_eval=anggaran), True))
        lain.append(("greedy", "Greedy", seed, {}, False))
    hasil = _jalankan(lain, a.data, a.proses)
    semua = ag + hasil
    for r in semua:
        if r["metode"] == "AG":
            r["metode"] = "AG terbaik"
    return pd.DataFrame(semua)


def gambar_final(df, folder):
    urut = ["AG terbaik", "AG versi UTS", "Simulated Annealing", "Hill Climbing", "Greedy"]
    urut = [u for u in urut if u in df.metode.unique()]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = [df[df.metode == u]["skor"] for u in urut]
    try:
        ax.boxplot(data, tick_labels=urut, showmeans=True)     # matplotlib >= 3.9
    except TypeError:
        ax.boxplot(data, labels=urut, showmeans=True)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("Biaya akhir (keras x100 + lunak), skala symlog")
    ax.set_title("Perbandingan metode (semakin kecil semakin baik)")
    ax.grid(alpha=.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "boxplot_perbandingan.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for u in urut:
        if u == "Greedy":
            ax.axhline(df[df.metode == u]["skor"].mean(), ls="--", color="gray",
                       label="Greedy (rata-rata)")
            continue
        kurva = [np.array(r) for r in df[df.metode == u]["_riwayat"].dropna()]
        if not kurva:
            continue
        L = min(len(k) for k in kurva)
        rata = np.mean([k[:L] for k in kurva], axis=0)
        ev = df[df.metode == u]["evaluasi"].mean()
        ax.plot(np.linspace(0, ev, L), rata, label=u)
    ax.set_yscale("log")
    ax.set_xlabel("Jumlah evaluasi fitness")
    ax.set_ylabel("Biaya terbaik (rata-rata run, skala log)")
    ax.set_title("Kurva konvergensi per metode")
    ax.grid(alpha=.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "konvergensi_perbandingan.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def pilih_konfigurasi_terbaik(df, dasar, varian):
    ring = _ringkas(df, "konfigurasi")
    nama_terbaik = ring.iloc[0]["konfigurasi"]
    for v in varian:
        if _nama(v) == nama_terbaik:
            return dasar.salin(**v), nama_terbaik
    return dasar, nama_terbaik


def main():
    p = argparse.ArgumentParser(description="Eksperimen AG penjadwalan (UAS)")
    p.add_argument("--mode", choices=["tuning", "grid", "ablasi", "final", "semua"], default="semua")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="hasil_eksperimen")
    p.add_argument("--gen", type=int, default=300)
    p.add_argument("--runs-tuning", type=int, default=10, help="run per konfigurasi saat tuning/ablasi")
    p.add_argument("--runs-final", type=int, default=30, help="run konfigurasi terbaik (minimal 30)")
    p.add_argument("--proses", type=int, default=1, help="jumlah proses paralel")
    p.add_argument("--cepat", action="store_true", help="versi ringkas (gen 100, 3 run tuning, 5 run final)")
    p.add_argument("--batas-detik", type=float, default=0,
                   help="hentikan dengan rapi setelah sekian detik; jalankan ulang perintah yang sama untuk melanjutkan")
    p.add_argument("--config-json", default=None,
                   help="konfigurasi terbaik (JSON) untuk mode final bila tidak menjalankan tuning")
    a = p.parse_args()
    if a.cepat:
        a.gen, a.runs_tuning, a.runs_final = 100, 3, 5
    os.makedirs(a.out, exist_ok=True)
    global _BATAS, _T0
    _BATAS, _T0 = a.batas_detik, time.time()
    _muat_cache(os.path.join(a.out, ".progres_eksperimen.jsonl"))
    dasar = Konfigurasi(gen=a.gen)
    t0 = time.time()
    terbaik = dasar

    if a.mode in ("tuning", "semua"):
        print(">> Tuning satu-faktor-per-waktu ...")
        df, varian = eksperimen_tuning(a, dasar)
        df.to_csv(os.path.join(a.out, "tuning_semua_run.csv"), index=False)
        ring = _ringkas(df, "konfigurasi")
        ring.to_csv(os.path.join(a.out, "tuning_ringkas.csv"), index=False)
        print(ring.to_string(index=False))
        terbaik, nama = pilih_konfigurasi_terbaik(df, dasar, varian)
        print(f"\nKonfigurasi terbaik: {nama}")
    if a.mode == "grid":
        print(">> Grid penuh ...")
        df, varian = eksperimen_grid(a, dasar)
        df.to_csv(os.path.join(a.out, "grid_semua_run.csv"), index=False)
        ring = _ringkas(df, "konfigurasi")
        ring.to_csv(os.path.join(a.out, "grid_ringkas.csv"), index=False)
        print(ring.head(15).to_string(index=False))
        terbaik, nama = pilih_konfigurasi_terbaik(df, dasar, varian)
        print(f"\nKonfigurasi terbaik: {nama}")
    if a.mode in ("ablasi", "semua"):
        print("\n>> Ablasi pengembangan ...")
        df, _ = eksperimen_ablasi(a, terbaik)
        df.to_csv(os.path.join(a.out, "ablasi_semua_run.csv"), index=False)
        ring = _ringkas(df, "konfigurasi")
        ring.to_csv(os.path.join(a.out, "ablasi_ringkas.csv"), index=False)
        print(ring.to_string(index=False))
    if a.mode in ("final", "semua"):
        if a.mode == "final" and a.config_json:
            d = json.load(open(a.config_json))
            d["bobot"] = Bobot(**d["bobot"])
            terbaik = Konfigurasi(**d)
        print("\n>> Perbandingan akhir ...")
        df = eksperimen_final(a, terbaik)
        simpan = df.drop(columns=[c for c in ("_riwayat",) if c in df])
        simpan.to_csv(os.path.join(a.out, "perbandingan_semua_run.csv"), index=False)
        ring = _ringkas(df, "metode")
        ring.to_csv(os.path.join(a.out, "perbandingan_ringkas.csv"), index=False)
        print(ring.to_string(index=False))
        uji = uji_statistik(df, "AG terbaik")
        uji.to_csv(os.path.join(a.out, "uji_statistik.csv"), index=False)
        print("\nUji statistik (acuan: AG terbaik):")
        print(uji.to_string(index=False))
        gambar_final(df, a.out)
        with open(os.path.join(a.out, "konfigurasi_terbaik.json"), "w") as f:
            json.dump(terbaik.dict(), f, indent=2)
    if _CACHE_FILE and os.path.exists(_CACHE_FILE) and a.mode in ("semua", "final"):
        os.remove(_CACHE_FILE)
    print(f"\nSelesai. Hasil di '{a.out}/'")


if __name__ == "__main__":
    try:
        main()
    except Berhenti:
        print("\nBATAS WAKTU TERCAPAI. Progres tersimpan - jalankan ULANG perintah yang sama untuk melanjutkan.")
        sys.exit(3)
