"""Unit test: python -m pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ag_uas import Bobot, Konfigurasi, Masalah, jalankan_ga           # noqa: E402
from ag_uas import operator_ag as op                                  # noqa: E402
from ag_uas.evaluasi import evaluasi, KOMPONEN_KERAS                  # noqa: E402
from ag_uas.pembanding import greedy, hill_climbing                   # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@pytest.fixture(scope="module")
def m():
    return Masalah.dari_folder(DATA, verbose=False)


def acak(m, P, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.integers(0, m.n_slot, (P, m.n))
    R = rng.integers(0, m.n_ruang, (P, m.n))
    return S, R


def referensi_lambat(m, s, r):
    """Hitung pelanggaran dengan loop berpasangan biasa (seperti UTS) sebagai pembanding."""
    h = dict.fromkeys(KOMPONEN_KERAS, 0)
    minor = 0
    for i in range(m.n):
        if m.mhs[i] > m.kap[r[i]]:
            h["kapasitas"] += 1
        if m.terblokir[s[i]]:
            h["slot_terblokir"] += 1
        for j in range(i + 1, m.n):
            if m.bentrok[s[i], s[j]]:
                h["dosen"] += int(m.dosen[i] == m.dosen[j])
                h["ruang"] += int(r[i] == r[j])
                h["kelompok"] += int(m.kel_bentrok[i, j])
                h["dpna_wajib"] += int(m.dpna_wajib[i, j])
                minor += int(m.dpna_minor[i, j])
    for f, l in m.pasangan_ab:
        h["ab_beda_slot"] += int(s[f] != s[l])
    pref = sum(int(m.pref_buruk[i, s[i]]) for i in range(m.n))
    return h, minor, pref


def test_data_dimuat(m):
    assert m.n == 90 and m.n_ruang == 10 and m.n_slot == 25
    assert len(m.slot_ok) == 23          # Jumat 09:30 & 12:00 beririsan jendela Jumatan


def test_slot_beririsan(m):
    # S03 (12:00-14:30) dan S04 (12:50-15:20) hari Senin harus dianggap bentrok
    ids = list(m.slot["id"])
    assert m.bentrok[ids.index("S03"), ids.index("S04")]
    assert not m.bentrok[ids.index("S01"), ids.index("S02")]
    assert not m.bentrok[ids.index("S01"), ids.index("S06")]          # beda hari


def test_evaluasi_vektor_sama_dengan_loop(m):
    S, R = acak(m, 6)
    e = evaluasi(m, S, R)
    for p in range(6):
        h, minor, pref = referensi_lambat(m, S[p], R[p])
        for k, v in h.items():
            assert e[k][p] == v, (k, p)
        assert e["dpna_minor"][p] == minor
        assert e["preferensi_dosen"][p] == pref


def test_jeda_manual(m):
    """Dua kuliah satu kelompok di blok 1 dan 3 pada hari yang sama -> 1 blok kosong."""
    S = np.full((1, m.n), m.slot_ok[0])
    g = 0
    kelas = m.gap_kelas[m.gap_grup == g]
    base = evaluasi(m, S, np.zeros_like(S))["jeda"][0]
    hari0 = m.hari_idx[m.slot_ok[0]]
    s_b1 = [s for s in m.slot_ok if m.hari_idx[s] == hari0 and m.blok_idx[s] == 0][0]
    s_b3 = [s for s in m.slot_ok if m.hari_idx[s] == hari0 and m.blok_idx[s] == 2][0]
    S[:] = [s for s in m.slot_ok if m.hari_idx[s] != hari0][0]
    S[0, kelas[0]], S[0, kelas[1]] = s_b1, s_b3
    j = evaluasi(m, S, np.zeros_like(S))["jeda"][0]
    # kelas lain (semua di hari berbeda & slot sama) tidak menambah jeda untuk grup 0
    S2 = S.copy()
    S2[0, kelas[1]] = s_b1
    assert j - evaluasi(m, S2, np.zeros_like(S))["jeda"][0] == 1


def test_operator_menjaga_bentuk_dan_sinkron_ab(m):
    rng = np.random.default_rng(1)
    S, R = op.populasi_awal(m, 20, rng)
    assert S.shape == (20, m.n) and (S[:, m.ab_f] == S[:, m.ab_l]).all()
    assert m.slot_ok.tolist().__contains__(int(S[0, 0]))
    assert (m.mhs[None, :] <= m.kap[R]).all()          # domain: ruang selalu cukup
    for kawin in op.CROSSOVER.values():
        a, b, c, d = kawin(m, S[:10], R[:10], S[10:], R[10:], rng)
        assert a.shape == c.shape == (10, m.n) and b.shape == d.shape == (10, m.n)
    S2, R2 = op.mutasi(m, S.copy(), R.copy(), 0.2, rng)
    assert (S2[:, m.ab_f] == S2[:, m.ab_l]).all()


def test_crossover_menjaga_pool_gen(m):
    """Anak hanya berisi gen milik salah satu induk (tidak ada gen baru)."""
    rng = np.random.default_rng(2)
    SA, RA = op.populasi_awal(m, 8, rng)
    SB, RB = op.populasi_awal(m, 8, rng)
    for kawin in op.CROSSOVER.values():
        c1s, c1r, c2s, c2r = kawin(m, SA, RA, SB, RB, rng)
        assert ((c1s == SA) | (c1s == SB)).all() and ((c2s == SA) | (c2s == SB)).all()
        assert ((c1r == RA) | (c1r == RB)).all()


def test_repair_tidak_menambah_pelanggaran(m):
    rng = np.random.default_rng(3)
    for _ in range(5):
        S, R = op.populasi_awal(m, 1, rng)
        s, r = S[0].copy(), R[0].copy()
        sebelum = evaluasi(m, s[None], r[None])["hard"][0]
        op.perbaiki(m, s, r, rng, maks_kelas=5, coba=30)
        sesudah = evaluasi(m, s[None], r[None])["hard"][0]
        assert sesudah <= sebelum


def test_ag_menemukan_jadwal_valid(m):
    r = jalankan_ga(m, 1, Konfigurasi(gen=60))
    assert r["hard"] == 0 and r["valid"]
    h = referensi_lambat(m, r["S"], r["R"])[0]
    assert sum(h.values()) == 0          # diverifikasi ulang dengan loop independen


def test_ag_reprodusibel(m):
    a = jalankan_ga(m, 7, Konfigurasi(gen=15))
    b = jalankan_ga(m, 7, Konfigurasi(gen=15))
    assert (a["S"] == b["S"]).all() and a["skor"] == b["skor"]


def test_elitisme_tidak_memburuk(m):
    r = jalankan_ga(m, 3, Konfigurasi(gen=40))
    skor = r["riwayat"]["best_skor"]
    assert all(skor[i + 1] <= skor[i] + 1e-9 for i in range(len(skor) - 1))


def test_pembanding_berjalan(m):
    g = greedy(m, 1)
    assert g["hard"] == 0
    h = hill_climbing(m, 1, n_eval=200)
    assert h["skor"] >= 0 and len(h["riwayat"]["best_skor"]) == 2
