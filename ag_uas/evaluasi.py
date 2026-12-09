"""Fungsi fitness berbobot (vektorisasi untuk seluruh populasi).

skor (biaya) = W_HARD * (jumlah pelanggaran kendala keras)
             + W_GAP  * (jumlah blok jeda kosong antar kuliah satu kelompok pada hari yang sama)
             + W_PREF * (jumlah kelas di slot yang tidak disukai dosen)
             + W_MINOR* (jumlah pasangan kelas dengan mahasiswa bersama <= ambang DPNA minor yang bentrok)
fitness = 1 / (1 + skor)      (semakin besar semakin baik, maks 1)

Pemilihan bobot (default): W_HARD = 100, kendala lunak masing-masing 1.
Alasan: jadwal terbaik pada data ini memiliki total penalti lunak puluhan poin, sehingga
satu pelanggaran keras (100) selalu lebih mahal daripada seluruh perbaikan lunak yang bisa
didapat dari mengorbankannya -> AG tidak akan "menukar" kelayakan dengan kenyamanan.
"""
from dataclasses import dataclass, asdict

import numpy as np

KOMPONEN_KERAS = ("dosen", "ruang", "kelompok", "dpna_wajib", "kapasitas",
                  "slot_terblokir", "ab_beda_slot")
KOMPONEN_LUNAK = ("jeda", "preferensi_dosen", "dpna_minor")


@dataclass
class Bobot:
    w_hard: float = 100.0
    w_gap: float = 1.0
    w_pref: float = 1.0
    w_minor: float = 1.0

    @classmethod
    def uts(cls):
        """Bobot AG versi UTS: tanpa jeda & preferensi, konflik minor 0,05, keras = 1."""
        return cls(w_hard=1.0, w_gap=0.0, w_pref=0.0, w_minor=0.05)

    def dict(self):
        return asdict(self)


def komponen(m, S, R):
    """Hitung semua komponen pelanggaran. S, R: array (P, n). Mengembalikan dict array (P,)."""
    S = np.asarray(S)
    R = np.asarray(R)
    P, n = S.shape
    ov = m.bentrok[S[:, :, None], S[:, None, :]]            # (P, n, n) slot beririsan
    sama_ruang = R[:, :, None] == R[:, None, :]
    t = m.triu
    out = {
        "dosen": (ov & (m.dosen_sama & t)).sum(axis=(1, 2)),
        "ruang": (ov & sama_ruang & t).sum(axis=(1, 2)),
        "kelompok": (ov & (m.kel_bentrok & t)).sum(axis=(1, 2)),
        "dpna_wajib": (ov & (m.dpna_wajib & t)).sum(axis=(1, 2)),
        "kapasitas": (m.mhs[None, :] > m.kap[R]).sum(axis=1),
        "slot_terblokir": m.terblokir[S].sum(axis=1),
        "ab_beda_slot": ((S[:, m.ab_f] != S[:, m.ab_l]).sum(axis=1)
                         if len(m.ab_f) else np.zeros(P, dtype=int)),
        "dpna_minor": (ov & (m.dpna_minor & t)).sum(axis=(1, 2)),
        "preferensi_dosen": m.pref_buruk[np.arange(n)[None, :], S].sum(axis=1),
    }
    out["jeda"] = _jeda(m, S)
    return out


def _jeda(m, S):
    """Jumlah blok kosong di antara kuliah pertama dan terakhir tiap kelompok per hari."""
    P = S.shape[0]
    if m.n_grup_jeda == 0:
        return np.zeros(P, dtype=int)
    G, D, B = m.n_grup_jeda, m.n_hari, m.n_blok
    Sg = S[:, m.gap_kelas]
    flat = ((np.arange(P)[:, None] * G + m.gap_grup[None, :]) * D
            + m.hari_idx[Sg]) * B + m.blok_idx[Sg]
    occ = np.zeros(P * G * D * B, dtype=bool)
    occ[flat.ravel()] = True
    occ = occ.reshape(P, G, D, B)
    cnt = occ.sum(-1)
    pertama = occ.argmax(-1)
    terakhir = B - 1 - occ[..., ::-1].argmax(-1)
    celah = np.where(cnt > 0, terakhir - pertama + 1 - cnt, 0)
    return celah.sum(axis=(1, 2))


def evaluasi(m, S, R, bobot=None):
    """Mengembalikan dict: komponen..., hard, soft, skor, fitness (semua array (P,))."""
    bobot = bobot or Bobot()
    k = komponen(m, S, R)
    hard = sum(k[c] for c in KOMPONEN_KERAS)
    soft = (bobot.w_gap * k["jeda"] + bobot.w_pref * k["preferensi_dosen"]
            + bobot.w_minor * k["dpna_minor"])
    skor = bobot.w_hard * hard + soft
    k.update(hard=hard, soft=soft, skor=skor, fitness=1.0 / (1.0 + skor))
    return k


def rincian(m, s, r, bobot=None):
    """Rincian satu individu sebagai dict skalar (untuk laporan / validasi)."""
    e = evaluasi(m, np.asarray(s)[None, :], np.asarray(r)[None, :], bobot)
    return {k: (float(v[0]) if k in ("soft", "skor", "fitness") else int(v[0]))
            for k, v in e.items()}
