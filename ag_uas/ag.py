"""Loop evolusi Algoritma Genetika (versi UAS)."""
import time
from dataclasses import dataclass, field, replace, asdict

import numpy as np

from .evaluasi import Bobot, evaluasi
from . import operator_ag as op


@dataclass
class Konfigurasi:
    # parameter dasar
    pop: int = 100
    gen: int = 300
    pc: float = 0.8
    pm: float = 0.05
    elit: int = 2
    seleksi: str = "turnamen"        # roulette | turnamen
    k_turnamen: int = 3
    crossover: str = "uniform"       # satu_titik | uniform | domain
    # pengembangan UAS (masing-masing bisa dimatikan untuk ablasi)
    adaptif: bool = True             # mutasi adaptif berbasis stagnasi
    pm_maks: float = 0.25
    jendela_stagnasi: int = 10
    repair_prob: float = 0.1         # peluang sebuah anak diperbaiki oleh repair operator
    repair_kelas: int = 3
    repair_coba: int = 12
    repair_elit: bool = True         # repair intensif pada individu terbaik tiap generasi
    lokal: bool = True               # pencarian lokal berbasis biaya (memetic) pada individu terbaik
    lokal_unit: int = 8
    lokal_coba: int = 16
    lokal_prob: float = 0.0          # peluang tiap anak ikut pencarian lokal (0 = hanya elit)
    imigran: float = 0.05            # porsi populasi yang diganti individu acak tiap generasi
    domain: bool = True              # inisialisasi/mutasi hanya slot non-Jumatan & ruang yang muat
    bobot: Bobot = field(default_factory=Bobot)
    # penghentian
    berhenti_jika_valid: bool = False
    stagnasi_berhenti: int = 0       # 0 = nonaktif

    def salin(self, **kw):
        return replace(self, **kw)

    def dict(self):
        d = asdict(self)
        d["bobot"] = self.bobot.dict()
        return d

    @classmethod
    def uts(cls, **kw):
        """AG dasar seperti UTS: tanpa kendala lunak baru, adaptif, repair, imigran, domain."""
        base = dict(adaptif=False, repair_prob=0.0, repair_elit=False, lokal=False,
                    imigran=0.0, domain=False, bobot=Bobot.uts(), gen=100)
        base.update(kw)
        return cls(**base)


def _ringkas_individu(e, i):
    return {k: (float(v[i]) if k in ("soft", "skor", "fitness") else int(v[i]))
            for k, v in e.items()}


def jalankan_ga(m, seed, cfg, bobot_nilai=None, callback=None):
    """Satu run AG. `bobot_nilai`: bobot untuk melaporkan skor akhir (default bobot UAS) agar
    AG versi UTS bisa dibandingkan dengan fungsi biaya yang sama."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    bobot_nilai = bobot_nilai or Bobot()
    pilih = op.SELEKSI[cfg.seleksi]
    kawin = op.CROSSOVER[cfg.crossover]

    S, R = op.populasi_awal(m, cfg.pop, rng, cfg.domain)
    n_imigran = int(round(cfg.imigran * cfg.pop))
    n_anak = cfg.pop - cfg.elit - n_imigran
    if n_anak < 0:
        raise ValueError("elit + imigran melebihi ukuran populasi")

    hist = {"best_fit": [], "avg_fit": [], "best_skor": [], "best_hard": [], "best_soft": []}
    pertama_valid = None
    terbaik_skor = np.inf
    stagnasi = 0
    krom_terbaik = None
    gen = 0
    eval_lokal = 0

    for gen in range(cfg.gen + 1):
        e = evaluasi(m, S, R, cfg.bobot)
        skor = e["skor"]
        urut = np.argsort(skor, kind="stable")
        b = urut[0]
        hist["best_fit"].append(float(e["fitness"][b]))
        hist["avg_fit"].append(float(e["fitness"].mean()))
        hist["best_skor"].append(float(skor[b]))
        hist["best_hard"].append(int(e["hard"][b]))
        hist["best_soft"].append(float(e["soft"][b]))
        if e["hard"][b] == 0 and pertama_valid is None:
            pertama_valid = gen
        if skor[b] < terbaik_skor - 1e-9:
            terbaik_skor = float(skor[b])
            krom_terbaik = (S[b].copy(), R[b].copy())
            stagnasi = 0
        else:
            stagnasi += 1
        if callback is not None:
            callback(gen, hist)
        if gen == cfg.gen:
            break
        if cfg.berhenti_jika_valid and e["hard"][b] == 0:
            break
        if cfg.stagnasi_berhenti and stagnasi >= cfg.stagnasi_berhenti:
            break

        # ---- generasi berikutnya
        pm = (op.pm_adaptif(cfg.pm, cfg.pm_maks, stagnasi, cfg.jendela_stagnasi)
              if cfg.adaptif else cfg.pm)
        pasangan = (n_anak + 1) // 2
        i1 = pilih(e["fitness"], pasangan, rng, ukuran=cfg.k_turnamen)
        i2 = pilih(e["fitness"], pasangan, rng, ukuran=cfg.k_turnamen)
        SA, RA, SB, RB = S[i1], R[i1], S[i2], R[i2]
        cS1, cR1, cS2, cR2 = kawin(m, SA, RA, SB, RB, rng)
        pakai = (rng.random(pasangan) < cfg.pc)[:, None]
        cS1, cR1 = np.where(pakai, cS1, SA), np.where(pakai, cR1, RA)
        cS2, cR2 = np.where(pakai, cS2, SB), np.where(pakai, cR2, RB)
        aS = np.concatenate([cS1, cS2])[:n_anak]
        aR = np.concatenate([cR1, cR2])[:n_anak]
        aS, aR = op.mutasi(m, aS, aR, pm, rng, cfg.domain)

        if cfg.repair_prob > 0 and n_anak > 0:
            for k in np.flatnonzero(rng.random(n_anak) < cfg.repair_prob):
                op.perbaiki(m, aS[k], aR[k], rng, cfg.repair_kelas, cfg.repair_coba)

        elit_idx = urut[:cfg.elit]
        eS, eR = S[elit_idx].copy(), R[elit_idx].copy()
        if cfg.repair_elit and cfg.repair_prob > 0 and e["hard"][b] > 0:
            op.perbaiki(m, eS[0], eR[0], rng, maks_kelas=5, coba=4 * cfg.repair_coba)
        if cfg.lokal:
            eval_lokal += op.perbaiki_biaya(m, eS[0], eR[0], rng, cfg.bobot,
                                            cfg.lokal_unit, cfg.lokal_coba)[1]
            if cfg.lokal_prob > 0:
                for k in np.flatnonzero(rng.random(n_anak) < cfg.lokal_prob):
                    eval_lokal += op.perbaiki_biaya(m, aS[k], aR[k], rng, cfg.bobot,
                                                    2, cfg.lokal_coba)[1]
        bagian_S, bagian_R = [eS, aS], [eR, aR]
        if n_imigran:
            iS, iR = op.populasi_awal(m, n_imigran, rng, cfg.domain)
            bagian_S.append(iS)
            bagian_R.append(iR)
        S, R = np.concatenate(bagian_S), np.concatenate(bagian_R)

    sS, sR = krom_terbaik
    akhir = evaluasi(m, sS[None, :], sR[None, :], bobot_nilai)
    ringkas = _ringkas_individu(akhir, 0)
    return {
        "seed": seed,
        "S": sS, "R": sR,
        "skor": ringkas["skor"], "hard": ringkas["hard"], "soft": ringkas["soft"],
        "jeda": ringkas["jeda"], "preferensi_dosen": ringkas["preferensi_dosen"],
        "dpna_minor": ringkas["dpna_minor"],
        "valid": ringkas["hard"] == 0,
        "generasi_valid_pertama": pertama_valid,
        "generasi_berjalan": gen,
        "evaluasi": cfg.pop * (gen + 1) + eval_lokal,
        "waktu_detik": time.perf_counter() - t0,
        "riwayat": hist,
        "metode": "AG",
    }
