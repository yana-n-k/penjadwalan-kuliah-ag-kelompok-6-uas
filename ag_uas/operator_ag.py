"""Operator genetika (ditulis sendiri, tanpa DEAP/PyGAD).

Kromosom = dua array integer panjang n (jumlah kelas): S[i] = indeks slot, R[i] = indeks ruang.
Satu gen = pasangan (S[i], R[i]). Populasi disimpan sebagai array (P, n) agar operator
dapat divektorisasi.
"""
import numpy as np


# ---------------------------------------------------------------- inisialisasi
def slot_acak(m, shape, rng, domain=True):
    if domain:
        return m.slot_ok[rng.integers(0, len(m.slot_ok), size=shape)]
    return rng.integers(0, m.n_slot, size=shape)


def ruang_acak(m, shape, rng, domain=True):
    """shape = (P, n). domain=True -> hanya ruang yang kapasitasnya cukup untuk kelas itu."""
    if domain:
        u = rng.random(shape)
        pos = np.minimum((u * m.layak_len[None, :]).astype(int), m.layak_len[None, :] - 1)
        return m.layak_pad[np.arange(m.n)[None, :], pos]
    return rng.integers(0, m.n_ruang, size=shape)


def sinkron_ab(m, S):
    """Kelas A/B satu mata kuliah diikat ke slot yang sama (mengikuti kelas pemimpin)."""
    if len(m.ab_f):
        S[:, m.ab_f] = S[:, m.ab_l]
    return S


def populasi_awal(m, pop, rng, domain=True):
    S = slot_acak(m, (pop, m.n), rng, domain)
    R = ruang_acak(m, (pop, m.n), rng, domain)
    return sinkron_ab(m, S), R


# ---------------------------------------------------------------- seleksi
def seleksi_roulette(fitness, k, rng, **_):
    """Roulette wheel: peluang terpilih sebanding dengan fitness."""
    p = fitness / fitness.sum()
    return rng.choice(len(fitness), size=k, p=p)


def seleksi_turnamen(fitness, k, rng, ukuran=3, **_):
    """Turnamen: ambil `ukuran` individu acak, fitness tertinggi menang."""
    kand = rng.integers(0, len(fitness), size=(k, ukuran))
    return kand[np.arange(k), np.argmax(fitness[kand], axis=1)]


SELEKSI = {"roulette": seleksi_roulette, "turnamen": seleksi_turnamen}


# ---------------------------------------------------------------- crossover
def cx_satu_titik(m, SA, RA, SB, RB, rng):
    n = SA.shape[1]
    titik = rng.integers(1, n, size=(SA.shape[0], 1))
    mask = np.arange(n)[None, :] < titik
    return (np.where(mask, SA, SB), np.where(mask, RA, RB),
            np.where(mask, SB, SA), np.where(mask, RB, RA))


def cx_uniform(m, SA, RA, SB, RB, rng):
    mask = rng.random(SA.shape) < 0.5
    return (np.where(mask, SA, SB), np.where(mask, RA, RB),
            np.where(mask, SB, SA), np.where(mask, RB, RA))


def cx_domain(m, SA, RA, SB, RB, rng):
    """Crossover khusus domain: yang ditukar adalah seluruh jadwal satu/lebih semester
    (kohort mahasiswa) sekaligus. Jadwal sebuah kohort yang sudah bebas bentrok internal
    tidak dipecah-pecah, sehingga blok gen yang baik lebih mungkin bertahan."""
    pilih = rng.random((SA.shape[0], m.n_sem)) < 0.5
    mask = pilih[:, m.sem_id]
    return (np.where(mask, SB, SA), np.where(mask, RB, RA),
            np.where(mask, SA, SB), np.where(mask, RA, RB))


CROSSOVER = {"satu_titik": cx_satu_titik, "uniform": cx_uniform, "domain": cx_domain}


# ---------------------------------------------------------------- mutasi
def mutasi(m, S, R, pm, rng, domain=True):
    """Tiap gen berpeluang pm: slot diganti (40%), ruang diganti (40%), atau keduanya (20%)."""
    mask = rng.random(S.shape) < pm
    tipe = rng.random(S.shape)
    ganti_s = mask & ((tipe < 0.4) | (tipe >= 0.8))
    ganti_r = mask & (tipe >= 0.4)
    S = np.where(ganti_s, slot_acak(m, S.shape, rng, domain), S)
    R = np.where(ganti_r, ruang_acak(m, R.shape, rng, domain), R)
    return sinkron_ab(m, S), R


def pm_adaptif(pm, pm_maks, stagnasi, jendela):
    """Mutasi adaptif: pm naik bertahap selama populasi stagnan, kembali ke pm dasar saat membaik."""
    return min(pm_maks, pm * (1.0 + stagnasi / max(1, jendela)))


# ---------------------------------------------------------------- repair
def _biaya_unit(m, s, r, unit, cs, cr):
    """Jumlah pelanggaran keras kelas-kelas dalam `unit` bila ditaruh di slot cs[k], ruang cr[k, :]."""
    K = len(cs)
    lain = np.ones(m.n, dtype=bool)
    lain[unit] = False
    ov = m.bentrok[cs[:, None], s[None, :]] & lain[None, :]
    tot = np.zeros(K, dtype=int)
    for a, u in enumerate(unit):
        tot += (ov & m.kons[u][None, :]).sum(axis=1)
        tot += (ov & (cr[:, a][:, None] == r[None, :])).sum(axis=1)
        tot += (m.mhs[u] > m.kap[cr[:, a]])
    tot += m.terblokir[cs] * len(unit)
    for a in range(len(unit)):
        for b in range(a + 1, len(unit)):
            tot += (cr[:, a] == cr[:, b]).astype(int) + int(m.kons[unit[a], unit[b]])
    return tot


def perbaiki(m, s, r, rng, maks_kelas=3, coba=12):
    """Repair operator (in-place pada s, r): ambil kelas yang paling banyak bentrok,
    coba `coba` posisi (slot, ruang) acak yang layak, pindahkan bila jumlah bentrok berkurang.
    Kelas A/B yang terikat dipindahkan sebagai satu unit."""
    ov = m.bentrok[s[:, None], s[None, :]]
    np.fill_diagonal(ov, False)
    konf = ((ov & m.kons).sum(axis=1) + (ov & (r[:, None] == r[None, :])).sum(axis=1)
            + m.terblokir[s] + (m.mhs > m.kap[r]))
    bermasalah = np.flatnonzero(konf > 0)
    if len(bermasalah) == 0:
        return 0
    rng.shuffle(bermasalah)
    bermasalah = bermasalah[np.argsort(-konf[bermasalah], kind="stable")][:maks_kelas]
    dipindah = 0
    for i in bermasalah:
        unit = m.unit[i]
        slot_cur = s[unit[0]]
        # kandidat 0 = posisi sekarang; separuh kandidat hanya ganti ruang (slot tetap),
        # separuh lagi pindah slot (+ ruang baru)
        n_ruang_saja = coba // 2
        cs = np.concatenate((
            [slot_cur], np.full(n_ruang_saja, slot_cur),
            m.slot_ok[rng.integers(0, len(m.slot_ok), coba - n_ruang_saja)]))
        cr = np.empty((coba + 1, len(unit)), dtype=int)
        cr[0] = r[unit]
        for a, u in enumerate(unit):
            cr[1:, a] = m.layak[u][rng.integers(0, len(m.layak[u]), coba)]
        biaya = _biaya_unit(m, s, r, unit, cs, cr)
        k = int(np.argmin(biaya))
        if biaya[k] < biaya[0]:
            s[unit] = cs[k]
            r[unit] = cr[k]
            dipindah += 1
    return dipindah


# ---------------------------------------------------------------- pencarian lokal (memetic)
def perbaiki_biaya(m, s, r, rng, bobot, n_unit=8, coba=16):
    """Pencarian lokal berbasis biaya total (keras + lunak), in-place pada s, r.
    Untuk `n_unit` unit acak: bangun `coba` tetangga (pindah slot unit / ganti ruang satu kelas),
    nilai semuanya sekaligus, pindah ke yang terbaik bila biayanya tidak lebih buruk."""
    from .evaluasi import evaluasi   # impor lokal agar tidak melingkar
    cur = float(evaluasi(m, s[None, :], r[None, :], bobot)["skor"][0])
    n_eval = 1
    for _ in range(n_unit):
        i = int(rng.integers(m.n))
        unit = m.unit[i]
        Sc = np.repeat(s[None, :], coba, axis=0)
        Rc = np.repeat(r[None, :], coba, axis=0)
        setengah = coba // 2
        # separuh: pindah slot satu unit (+ ruang baru anggota unit)
        Sc[:setengah][:, unit] = m.slot_ok[rng.integers(0, len(m.slot_ok), setengah)][:, None]
        for u in unit:
            Rc[:setengah, u] = m.layak[u][rng.integers(0, len(m.layak[u]), setengah)]
        # separuh lain: ganti ruang satu kelas saja
        Rc[setengah:, i] = m.layak[i][rng.integers(0, len(m.layak[i]), coba - setengah)]
        sk = evaluasi(m, Sc, Rc, bobot)["skor"]
        n_eval += coba
        k = int(np.argmin(sk))
        if sk[k] <= cur:
            if sk[k] < cur:
                s[:], r[:] = Sc[k], Rc[k]
            cur = float(sk[k])
    return cur, n_eval
