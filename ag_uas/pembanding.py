"""Metode pembanding: AG versi UTS, Hill Climbing, Simulated Annealing, Greedy.

Semua metode dinilai dengan fungsi biaya UAS yang sama (Bobot default) dan, untuk
Hill Climbing / SA / AG, diberi anggaran evaluasi fitness yang sama agar adil.
"""
import time

import numpy as np

from .ag import Konfigurasi, jalankan_ga
from .evaluasi import Bobot, evaluasi
from . import operator_ag as op


def _hasil(m, nama, seed, S, R, riwayat, evaluasi_n, t0, bobot):
    e = evaluasi(m, S[None, :], R[None, :], bobot)
    return {
        "seed": seed, "S": S, "R": R, "metode": nama,
        "skor": float(e["skor"][0]), "hard": int(e["hard"][0]), "soft": float(e["soft"][0]),
        "jeda": int(e["jeda"][0]), "preferensi_dosen": int(e["preferensi_dosen"][0]),
        "dpna_minor": int(e["dpna_minor"][0]), "valid": int(e["hard"][0]) == 0,
        "generasi_valid_pertama": None, "generasi_berjalan": None,
        "evaluasi": evaluasi_n, "waktu_detik": time.perf_counter() - t0,
        "riwayat": riwayat,
    }


# ------------------------------------------------------------------ AG versi UTS
def ag_uts(m, seed, pop=100, gen=100, pc=0.8, pm=0.05, seleksi="turnamen", crossover="uniform"):
    """AG dasar UTS: inisialisasi acak penuh, fitness tanpa jeda/preferensi (konflik minor 0,05),
    tanpa mutasi adaptif / repair / imigran. Skor akhir dinilai dengan biaya UAS."""
    cfg = Konfigurasi.uts(pop=pop, gen=gen, pc=pc, pm=pm, seleksi=seleksi, crossover=crossover)
    r = jalankan_ga(m, seed, cfg, bobot_nilai=Bobot())
    r["metode"] = "AG versi UTS"
    return r


# ------------------------------------------------------------------ tetangga (dipakai HC & SA)
def _tetangga(m, S, R, rng):
    S2, R2 = S.copy(), R.copy()
    i = int(rng.integers(m.n))
    unit = m.unit[i]
    if rng.random() < 0.5:                      # pindah slot satu unit (A/B ikut)
        S2[unit] = m.slot_ok[rng.integers(len(m.slot_ok))]
        for u in unit:
            R2[u] = m.layak[u][rng.integers(len(m.layak[u]))]
    else:                                        # ganti ruang satu kelas
        R2[i] = m.layak[i][rng.integers(len(m.layak[i]))]
    return S2, R2


def _biaya(m, S, R, bobot):
    return float(evaluasi(m, S[None, :], R[None, :], bobot)["skor"][0])


def _awal(m, rng):
    S, R = op.populasi_awal(m, 1, rng, domain=True)
    return S[0], R[0]


def _catat(riwayat, terbaik, n_eval, tiap):
    if n_eval % tiap == 0:
        riwayat["best_skor"].append(terbaik)
        riwayat["best_fit"].append(1.0 / (1.0 + terbaik))


def _riwayat_kosong():
    return {"best_fit": [], "avg_fit": [], "best_skor": [], "best_hard": [], "best_soft": []}


# ------------------------------------------------------------------ Hill Climbing
def hill_climbing(m, seed, n_eval=30000, tiap=100, bobot=None):
    """Hill climbing first-improvement (gerak sideways diterima). Satu kali mulai acak."""
    bobot = bobot or Bobot()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    S, R = _awal(m, rng)
    cur = _biaya(m, S, R, bobot)
    riw = _riwayat_kosong()
    for k in range(1, n_eval + 1):
        S2, R2 = _tetangga(m, S, R, rng)
        c2 = _biaya(m, S2, R2, bobot)
        if c2 <= cur:
            S, R, cur = S2, R2, c2
        _catat(riw, cur, k, tiap)
    return _hasil(m, "Hill Climbing", seed, S, R, riw, n_eval, t0, bobot)


# ------------------------------------------------------------------ Simulated Annealing
def simulated_annealing(m, seed, n_eval=30000, t_awal=50.0, t_akhir=0.1, tiap=100, bobot=None):
    """SA dengan pendinginan geometrik. Suhu awal 50 membuat pelanggaran keras (100) jarang
    diterima sejak awal, sedangkan kendala lunak (1) mudah dipertukarkan."""
    bobot = bobot or Bobot()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    S, R = _awal(m, rng)
    cur = _biaya(m, S, R, bobot)
    best, bS, bR = cur, S.copy(), R.copy()
    alpha = (t_akhir / t_awal) ** (1.0 / n_eval)
    T = t_awal
    riw = _riwayat_kosong()
    for k in range(1, n_eval + 1):
        S2, R2 = _tetangga(m, S, R, rng)
        c2 = _biaya(m, S2, R2, bobot)
        d = c2 - cur
        if d <= 0 or rng.random() < np.exp(-d / T):
            S, R, cur = S2, R2, c2
            if cur < best:
                best, bS, bR = cur, S.copy(), R.copy()
        T *= alpha
        _catat(riw, best, k, tiap)
    return _hasil(m, "Simulated Annealing", seed, bS, bR, riw, n_eval, t0, bobot)


# ------------------------------------------------------------------ Greedy
def greedy(m, seed=0, bobot=None):
    """Konstruktif: kelas (unit A/B) paling sulit dulu, tiap unit ditaruh di slot dengan
    biaya terkecil terhadap kelas yang sudah ditempatkan; ruang = yang paling pas kapasitasnya.
    Seed hanya mengacak urutan seri/pemutus kesamaan."""
    bobot = bobot or Bobot()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n = m.n
    S = np.full(n, -1)
    R = np.full(n, -1)
    ditaruh = np.zeros(n, dtype=bool)
    derajat = m.kons.sum(axis=1) + m.dpna_minor.sum(axis=1)
    unit_unik, terlihat = [], set()
    for i in range(n):
        if i not in terlihat:
            unit_unik.append(m.unit[i])
            terlihat.update(m.unit[i].tolist())
    kesulitan = [sum(derajat[u] for u in un) + 0.5 * rng.random() for un in unit_unik]
    for un in [unit_unik[k] for k in np.argsort(kesulitan)[::-1]]:
        terbaik, pilihan = np.inf, None
        for sl in rng.permutation(m.slot_ok):
            aktif = ditaruh & m.bentrok[sl, np.where(ditaruh, S, 0)]
            ruang_terpakai = set(R[aktif].tolist())
            biaya, ruang_pilih = 0.0, []
            for u in un:
                biaya += bobot.w_hard * (aktif & m.kons[u]).sum()
                biaya += bobot.w_minor * (aktif & m.dpna_minor[u]).sum()
                biaya += bobot.w_pref * m.pref_buruk[u, sl]
                bebas = [r for r in m.layak[u][np.argsort(m.kap[m.layak[u]], kind="stable")]
                         if r not in ruang_terpakai and r not in ruang_pilih]
                if bebas:
                    ruang_pilih.append(bebas[0])
                else:
                    ruang_pilih.append(int(m.layak[u][0]))
                    biaya += bobot.w_hard
            biaya += 1e-3 * rng.random()
            if biaya < terbaik:
                terbaik, pilihan = biaya, (sl, ruang_pilih)
        sl, rr = pilihan
        for u, r_ in zip(un, rr):
            S[u], R[u], ditaruh[u] = sl, r_, True
    return _hasil(m, "Greedy", seed, S, R, _riwayat_kosong(), 0, t0, bobot)
