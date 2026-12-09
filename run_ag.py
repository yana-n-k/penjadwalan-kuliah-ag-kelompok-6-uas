"""Jalankan AG penjadwalan (UAS) dari command line.

Contoh:
    python run_ag.py --data data --runs 10 --gen 300
    python run_ag.py --data data --crossover domain --seleksi roulette --pop 200
"""
import argparse

from ag_uas import Bobot, Konfigurasi, Masalah, jalankan_ga
from ag_uas.keluaran import simpan_hasil


def buat_parser():
    p = argparse.ArgumentParser(description="AG penjadwalan kuliah - UAS Kelompok 6")
    p.add_argument("--data", default="data", help="folder berisi file CSV")
    p.add_argument("--out", default="hasil", help="folder output")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--seed-awal", type=int, default=1)
    p.add_argument("--pop", type=int, default=100)
    p.add_argument("--gen", type=int, default=300)
    p.add_argument("--pc", type=float, default=0.8)
    p.add_argument("--pm", type=float, default=0.05)
    p.add_argument("--elit", type=int, default=2)
    p.add_argument("--seleksi", choices=["roulette", "turnamen"], default="turnamen")
    p.add_argument("--crossover", choices=["satu_titik", "uniform", "domain"], default="uniform")
    p.add_argument("--w-hard", type=float, default=100.0, help="bobot kendala keras")
    p.add_argument("--w-gap", type=float, default=1.0, help="bobot jeda panjang mahasiswa")
    p.add_argument("--w-pref", type=float, default=1.0, help="bobot preferensi waktu dosen")
    p.add_argument("--w-minor", type=float, default=1.0, help="bobot konflik DPNA minor")
    p.add_argument("--tanpa-adaptif", dest="adaptif", action="store_false")
    p.add_argument("--tanpa-repair", dest="repair", action="store_false")
    p.add_argument("--tanpa-imigran", dest="imigran", action="store_false")
    p.add_argument("--tanpa-lokal", dest="lokal", action="store_false")
    p.add_argument("--tanpa-blokir-jumat", dest="blokir_jumat", action="store_false")
    p.add_argument("--tanpa-paralel-ab", dest="paralel_ab", action="store_false")
    p.add_argument("--berhenti-jika-valid", action="store_true")
    return p


def konfigurasi_dari_args(a):
    return Konfigurasi(
        pop=a.pop, gen=a.gen, pc=a.pc, pm=a.pm, elit=a.elit, seleksi=a.seleksi,
        crossover=a.crossover, adaptif=a.adaptif,
        repair_prob=0.1 if a.repair else 0.0, repair_elit=a.repair,
        imigran=0.05 if a.imigran else 0.0, lokal=a.lokal,
        bobot=Bobot(a.w_hard, a.w_gap, a.w_pref, a.w_minor),
        berhenti_jika_valid=a.berhenti_jika_valid)


def main():
    a = buat_parser().parse_args()
    m = Masalah.dari_folder(a.data, blokir_jumat=a.blokir_jumat, paralel_ab=a.paralel_ab)
    cfg = konfigurasi_dari_args(a)
    print("Data:", m.ringkas())
    print("Konfigurasi:", cfg.dict(), "\n")
    hasil = []
    for k in range(a.runs):
        seed = a.seed_awal + k
        r = jalankan_ga(m, seed, cfg)
        hasil.append(r)
        print(f"Run {k + 1:>2} (seed {seed:>3}): hard={r['hard']} soft={r['soft']:.0f} "
              f"(jeda={r['jeda']}, pref={r['preferensi_dosen']}, minor={r['dpna_minor']}) "
              f"valid pertama di gen={r['generasi_valid_pertama']} waktu={r['waktu_detik']:.1f}s")
    terbaik, grid, detail, valid, ringkas = simpan_hasil(m, hasil, a.out)
    print("\n=== RINGKASAN ===")
    print(f"Run valid (tanpa pelanggaran keras): {int(ringkas['valid'].sum())} dari {a.runs}")
    print(f"Biaya rata-rata: {ringkas['skor'].mean():.2f} | terbaik: {ringkas['skor'].min():.2f} "
          f"(seed {terbaik['seed']})")
    print(f"Generasi valid pertama (rata-rata): "
          f"{ringkas['generasi_valid_pertama'].dropna().mean():.1f}")
    print("\nValidasi jadwal terbaik:")
    print(valid.to_string(index=False))
    print(f"\nHasil disimpan di folder '{a.out}/'")


if __name__ == "__main__":
    main()
