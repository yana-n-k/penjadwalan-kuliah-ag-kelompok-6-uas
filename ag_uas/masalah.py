"""Pemodelan masalah penjadwalan kuliah (University Course Timetabling).

Semua kendala dipra-hitung menjadi matriks NumPy supaya fitness satu populasi
dapat dievaluasi sekaligus (vektorisasi) -> jauh lebih cepat daripada loop
berpasangan ala UTS, sehingga eksperimen 30 run x banyak konfigurasi layak dijalankan.
"""
import os
import re

import numpy as np
import pandas as pd

JUMAT_MULAI = "11:00"
JUMAT_SELESAI = "12:50"
# Asumsi bila file preferensi dosen tidak ada: semua dosen menghindari slot sore terakhir.
PREF_DEFAULT = pd.DataFrame([{"dosen_id": "*", "hari_hindari": "", "slot_hindari": "5"}])


def cari_csv(folder, kata):
    """Cari file .csv di folder. Nama yang diawali `kata` diutamakan (mis. 'dosen.csv',
    bukan 'preferensi_dosen.csv'); jika tidak ada, pakai yang namanya mengandung `kata`."""
    semua = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]
    cocok = [f for f in semua if f.lower().startswith(kata)] or \
            [f for f in semua if kata in f.lower()]
    if not cocok:
        raise FileNotFoundError(
            f"Tidak ada file .csv yang namanya mengandung '{kata}' di '{os.path.abspath(folder)}'")
    cocok.sort(key=lambda f: os.path.getmtime(os.path.join(folder, f)), reverse=True)
    return os.path.join(folder, cocok[0])


def ke_menit(jam):
    h, m = str(jam).strip().split(":")
    return int(h) * 60 + int(m)


def _induk(kode):
    return kode.rsplit("-", 1)[0] if "-" in kode else kode


def kelompok_beririsan(a, b):
    """Dua himpunan kelompok beririsan jika sama, atau salah satunya induk (mis. V vs V-A)."""
    for x in a:
        for y in b:
            if x == y or x == _induk(y) or y == _induk(x):
                return True
    return False


def _bersihkan(df, kolom_wajib):
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff").lower() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("unnamed")]]
    df = df.dropna(how="all")
    kosong = [c for c in df.columns if df[c].isna().all() and c not in kolom_wajib]
    df = df.drop(columns=kosong)
    hilang = [c for c in kolom_wajib if c not in df.columns]
    if hilang:
        raise ValueError(f"Kolom wajib tidak ada: {hilang}")
    return df.reset_index(drop=True)


class Masalah:
    """Data + matriks kendala. Satu gen = (slot, ruang) untuk satu kelas."""

    def __init__(self, mk, dosen, ruang, slot, konflik=None, preferensi=None,
                 blokir_jumat=True, paralel_ab=True, ambang_minor=3, verbose=True):
        self.verbose = verbose
        mk = _bersihkan(mk, ["id", "nama", "kelas", "semester", "sks", "dosen_id",
                             "jumlah_mhs", "kelompok_mhs"])
        mk = mk[mk["id"].astype(str).str.match(r"^MK\d+")].reset_index(drop=True)
        self.mk = mk
        self.dosen_df = _bersihkan(dosen, ["id", "nama"])
        self.ruang = _bersihkan(ruang, ["id", "nama", "kapasitas"])
        self.slot = _bersihkan(slot, ["id", "hari", "slot_ke", "jam_mulai", "jam_selesai"])

        self.n = len(self.mk)
        self.n_slot = len(self.slot)
        self.n_ruang = len(self.ruang)
        self.ids = self.mk["id"].astype(str).tolist()
        self.dosen = self.mk["dosen_id"].astype(str).tolist()
        self.mhs = self.mk["jumlah_mhs"].astype(int).to_numpy()
        self.kap = self.ruang["kapasitas"].astype(int).to_numpy()
        self.kelompok = self.mk["kelompok_mhs"].astype(str).tolist()
        self.kelompok_set = [{x.strip() for x in k.split(";") if x.strip() not in ("", "-")}
                             for k in self.kelompok]
        self.semester = self.mk["semester"].astype(str).tolist()
        sem_unik = list(dict.fromkeys(self.semester))
        self.sem_id = np.array([sem_unik.index(s) for s in self.semester])
        self.n_sem = len(sem_unik)

        self._siapkan_slot(blokir_jumat)
        self._siapkan_ruang()
        self._siapkan_kelompok()
        self._siapkan_ab(paralel_ab)
        self._siapkan_konflik(konflik, ambang_minor)
        self._siapkan_preferensi(preferensi)
        self._siapkan_grup_jeda()
        self._cek_data()
        self.triu = np.triu(np.ones((self.n, self.n), dtype=bool), k=1)

    # ------------------------------------------------------------------ loader
    @classmethod
    def dari_folder(cls, folder=".", **kw):
        baca = lambda kata: pd.read_csv(cari_csv(folder, kata), encoding="utf-8-sig")
        try:
            konflik = baca("konflik")
        except FileNotFoundError:
            konflik = None
        try:
            pref = baca("preferensi")
        except FileNotFoundError:
            pref = None
        return cls(baca("matakuliah"), baca("dosen"), baca("ruang"), baca("slot"),
                   konflik=konflik, preferensi=pref, **kw)

    # ------------------------------------------------------------------ slot
    def _siapkan_slot(self, blokir_jumat):
        mulai = self.slot["jam_mulai"].apply(ke_menit).to_numpy()
        selesai = self.slot["jam_selesai"].apply(ke_menit).to_numpy()
        hari = self.slot["hari"].astype(str).str.strip().tolist()
        hari_unik = list(dict.fromkeys(hari))
        self.hari_unik = hari_unik
        self.hari_idx = np.array([hari_unik.index(h) for h in hari])
        self.n_hari = len(hari_unik)
        # blok waktu = peringkat jam mulai (dibulatkan ke jam): 07:00, 09:30, 12:00/12:50, 14:30
        jam_bulat = (mulai // 60)
        blok_unik = sorted(set(jam_bulat.tolist()))
        self.blok_idx = np.array([blok_unik.index(j) for j in jam_bulat])
        self.n_blok = len(blok_unik)
        self.slot_ke = self.slot["slot_ke"].astype(int).to_numpy()

        hari_arr = np.array(hari)
        self.bentrok = ((hari_arr[:, None] == hari_arr[None, :])
                        & (mulai[:, None] < selesai[None, :])
                        & (mulai[None, :] < selesai[:, None]))
        self.terblokir = np.zeros(self.n_slot, dtype=bool)
        if blokir_jumat:
            mb, sb = ke_menit(JUMAT_MULAI), ke_menit(JUMAT_SELESAI)
            jumat = np.array([h.lower() == "jumat" for h in hari])
            self.terblokir = jumat & (mulai < sb) & (mb < selesai)
        self.slot_ok = np.flatnonzero(~self.terblokir)

    # ------------------------------------------------------------------ ruang
    def _siapkan_ruang(self):
        self.layak = []
        for i in range(self.n):
            ok = np.flatnonzero(self.kap >= self.mhs[i])
            if len(ok) == 0:
                if self.verbose:
                    print(f"PERINGATAN: {self.ids[i]} ({self.mhs[i]} mhs) melebihi ruang terbesar.")
                ok = np.array([int(np.argmax(self.kap))])
            self.layak.append(ok)
        self.layak_len = np.array([len(x) for x in self.layak])
        self.layak_pad = np.zeros((self.n, self.layak_len.max()), dtype=int)
        for i, x in enumerate(self.layak):
            self.layak_pad[i, :len(x)] = x

    # ------------------------------------------------------------------ kelompok & dosen
    def _siapkan_kelompok(self):
        n = self.n
        d = np.array(self.dosen)
        self.dosen_sama = (d[:, None] == d[None, :]) & ~np.eye(n, dtype=bool)
        self.kel_bentrok = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(i + 1, n):
                if kelompok_beririsan(self.kelompok_set[i], self.kelompok_set[j]):
                    self.kel_bentrok[i, j] = self.kel_bentrok[j, i] = True

    # ------------------------------------------------------------------ kelas A/B sejadwal
    def _siapkan_ab(self, aktif):
        self.pasangan_ab = []
        grup = {}
        for i in range(self.n):
            kls = str(self.mk.loc[i, "kelas"]).strip().upper()
            if kls in ("", "-", "NAN"):
                continue
            grup.setdefault((str(self.mk.loc[i, "nama"]).strip().lower(), self.semester[i]),
                            []).append(i)
        if aktif:
            for (nama, _), idx in grup.items():
                if len(idx) < 2:
                    continue
                idx = sorted(idx, key=lambda i: str(self.mk.loc[i, "kelas"]).strip().upper())
                pemimpin = idx[0]
                for f in idx[1:]:
                    if self.dosen[f] == self.dosen[pemimpin]:
                        if self.verbose:
                            print(f"PERINGATAN: {self.ids[pemimpin]} & {self.ids[f]} ({nama}) "
                                  "dosen sama -> tidak disejadwalkan bersamaan.")
                        continue
                    self.pasangan_ab.append((f, pemimpin))
        self.ab_f = np.array([f for f, _ in self.pasangan_ab], dtype=int)
        self.ab_l = np.array([l for _, l in self.pasangan_ab], dtype=int)
        # "unit" = kelas yang harus berpindah slot bersama-sama
        unit = {i: [i] for i in range(self.n)}
        for f, l in self.pasangan_ab:
            anggota = sorted(set(unit[l]) | set(unit[f]))
            for a in anggota:
                unit[a] = anggota
        self.unit = [np.array(unit[i], dtype=int) for i in range(self.n)]

    # ------------------------------------------------------------------ konflik DPNA
    def _siapkan_konflik(self, konflik, ambang_minor):
        n = self.n
        self.dpna_wajib = np.zeros((n, n), dtype=bool)
        self.dpna_minor = np.zeros((n, n), dtype=bool)
        self.n_pasangan_dpna = 0
        if konflik is None:
            if self.verbose:
                print("PERINGATAN: konflik_dpna tidak ada -> hanya konflik kelompok & dosen.")
        else:
            kf = _bersihkan(konflik, ["id_a", "id_b", "overlap"])
            idx = {v: i for i, v in enumerate(self.ids)}
            for r in kf.itertuples():
                a, b = str(r.id_a), str(r.id_b)
                if a not in idx or b not in idx:
                    if self.verbose:
                        print(f"PERINGATAN: pasangan konflik {a}-{b} tidak ada di matakuliah.csv")
                    continue
                i, j = idx[a], idx[b]
                if self.kel_bentrok[i, j]:
                    continue
                tujuan = self.dpna_wajib if int(r.overlap) > ambang_minor else self.dpna_minor
                tujuan[i, j] = tujuan[j, i] = True
                self.n_pasangan_dpna += 1
        # matriks gabungan untuk kendala keras antar-kelas pada slot yang beririsan
        self.kons = self.dosen_sama | self.kel_bentrok | self.dpna_wajib

    # ------------------------------------------------------------------ preferensi dosen (lunak)
    def _siapkan_preferensi(self, preferensi):
        pref = PREF_DEFAULT if preferensi is None else _bersihkan(
            preferensi, ["dosen_id", "hari_hindari", "slot_hindari"])
        hari_lower = [h.lower() for h in self.hari_unik]
        hindari = {}   # dosen_id -> vektor bool (n_slot)
        for r in pref.itertuples():
            v = np.zeros(self.n_slot, dtype=bool)
            for h in re.split(r"[;,]", str(r.hari_hindari)):
                h = h.strip().lower()
                if h and h != "nan":
                    v |= np.array([self.slot.loc[s, "hari"].strip().lower() == h
                                   for s in range(self.n_slot)])
            for k in re.split(r"[;,]", str(r.slot_hindari)):
                k = k.strip()
                if k and k.lower() != "nan":
                    v |= (self.slot_ke == int(float(k)))
            hindari.setdefault(str(r.dosen_id), np.zeros(self.n_slot, dtype=bool))
            hindari[str(r.dosen_id)] |= v
        semua = hindari.get("*", np.zeros(self.n_slot, dtype=bool))
        self.pref_buruk = np.zeros((self.n, self.n_slot), dtype=bool)
        for i, d in enumerate(self.dosen):
            self.pref_buruk[i] = semua | hindari.get(d, False)

    # ------------------------------------------------------------------ jeda panjang (lunak)
    def _siapkan_grup_jeda(self):
        token = sorted({t for s in self.kelompok_set for t in s})
        induk_punya_anak = {_induk(t) for t in token if "-" in t}
        daun = [t for t in token if t not in induk_punya_anak]
        kelas, grup = [], []
        g = 0
        self.nama_grup_jeda = []
        for t in daun:
            anggota = [i for i in range(self.n) if kelompok_beririsan({t}, self.kelompok_set[i])]
            if len(anggota) < 2:
                continue
            kelas += anggota
            grup += [g] * len(anggota)
            self.nama_grup_jeda.append(t)
            g += 1
        self.gap_kelas = np.array(kelas, dtype=int)
        self.gap_grup = np.array(grup, dtype=int)
        self.n_grup_jeda = g

    # ------------------------------------------------------------------ validasi data
    def _cek_data(self):
        if not self.verbose:
            return
        for i in range(self.n):
            if not self.kelompok_set[i]:
                print(f"PERINGATAN: {self.ids[i]} tanpa kelompok mahasiswa valid.")
        idd = set(self.dosen_df["id"].astype(str))
        for d in set(self.dosen):
            if d not in idd:
                print(f"PERINGATAN: dosen_id {d} tidak ada di dosen.csv")
        # kelas yang hanya muat di segelintir ruang -> indikator kelayakan
        sempit = [(self.ids[i], int(self.mhs[i]), len(self.layak[i]))
                  for i in range(self.n) if len(self.layak[i]) <= 1]
        if sempit:
            print("CATATAN: kelas dengan <=1 ruang layak:", sempit)

    # ------------------------------------------------------------------ ringkas
    def ringkas(self):
        return (f"{self.n} kelas, {self.dosen_df.shape[0]} dosen, {self.n_ruang} ruang, "
                f"{self.n_slot} slot ({int(self.slot_ok.size)} boleh dipakai), "
                f"{len(self.pasangan_ab)} pasangan A/B sejadwal, "
                f"{self.n_pasangan_dpna} pasangan konflik DPNA, "
                f"{self.n_grup_jeda} kelompok untuk cek jeda")
