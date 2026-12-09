import os

import pandas as pd
import streamlit as st

from ag_uas import Bobot, Konfigurasi, Masalah, jalankan_ga
from ag_uas.keluaran import (buat_tabel, excel_bytes, gambar_konvergensi, tabel_validasi)

FOLDER_BAWAAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BERKAS = {"matakuliah": True, "dosen": True, "ruang": True, "slot_waktu": True,
          "konflik_dpna": False, "preferensi_dosen": False}

st.set_page_config(page_title="Penjadwalan Kuliah - AG", layout="wide")
st.title("Optimasi Penjadwalan Kuliah dengan Algoritma Genetika")
st.caption("UAS Algoritma Genetika - Kelompok 6")

def baca_data():
    st.sidebar.header("1. Data")
    pakai_unggahan = st.sidebar.toggle("Unggah file CSV sendiri", value=False)
    frames = {}
    if pakai_unggahan:
        for nama, wajib in BERKAS.items():
            f = st.sidebar.file_uploader(f"{nama}.csv" + (" (wajib)" if wajib else " (opsional)"),
                                         type="csv", key=nama)
            if f is not None:
                frames[nama] = pd.read_csv(f, encoding="utf-8-sig")
        kurang = [n for n, w in BERKAS.items() if w and n not in frames]
        if kurang:
            st.info("Unggah dulu file wajib: " + ", ".join(f"{k}.csv" for k in kurang))
            return None
    else:
        for nama in BERKAS:
            path = os.path.join(FOLDER_BAWAAN, f"{nama}.csv")
            if os.path.exists(path):
                frames[nama] = pd.read_csv(path, encoding="utf-8-sig")
    return frames


frames = baca_data()
if frames is None:
    st.stop()

blokir = st.sidebar.checkbox("Blokir jam Jumatan (11.00-12.50)", value=True)
paralel = st.sidebar.checkbox("Kelas A/B satu mata kuliah disejadwalkan bersamaan", value=True)
try:
    masalah = Masalah(frames["matakuliah"], frames["dosen"], frames["ruang"],
                      frames["slot_waktu"], konflik=frames.get("konflik_dpna"),
                      preferensi=frames.get("preferensi_dosen"),
                      blokir_jumat=blokir, paralel_ab=paralel, verbose=False)
except Exception as e:           # data tidak valid
    st.error(f"Data tidak valid: {e}")
    st.stop()
st.success("Data dimuat: " + masalah.ringkas())
with st.expander("Lihat data mata kuliah"):
    st.dataframe(masalah.mk, width="stretch", hide_index=True)

st.sidebar.header("2. Parameter AG")
pop = st.sidebar.select_slider("Ukuran populasi", [50, 100, 200], value=100)
gen = st.sidebar.slider("Jumlah generasi", 20, 1000, 300, step=10)
pc = st.sidebar.select_slider("Probabilitas crossover", [0.6, 0.8, 0.9], value=0.8)
pm = st.sidebar.select_slider("Probabilitas mutasi", [0.01, 0.05, 0.1], value=0.05)
seleksi = st.sidebar.selectbox("Seleksi", ["turnamen", "roulette"])
crossover = st.sidebar.selectbox("Crossover", ["uniform", "satu_titik", "domain"])
elit = st.sidebar.number_input("Elitisme (jumlah individu)", 0, 10, 2)
runs = st.sidebar.number_input("Jumlah run (seed berbeda)", 1, 30, 3)
seed = st.sidebar.number_input("Seed awal", 0, 10_000, 1)

st.sidebar.header("3. Pengembangan UAS")
adaptif = st.sidebar.checkbox("Mutasi adaptif", value=True)
repair = st.sidebar.checkbox("Repair operator", value=True)
imigran = st.sidebar.checkbox("Random immigrants", value=True)
lokal = st.sidebar.checkbox("Pencarian lokal (memetic)", value=True)

st.sidebar.header("4. Bobot fitness")
w_hard = st.sidebar.number_input("Kendala keras", 1.0, 10_000.0, 100.0)
w_gap = st.sidebar.number_input("Jeda panjang mahasiswa", 0.0, 100.0, 1.0)
w_pref = st.sidebar.number_input("Preferensi waktu dosen", 0.0, 100.0, 1.0)
w_minor = st.sidebar.number_input("Konflik DPNA minor", 0.0, 100.0, 1.0)

cfg = Konfigurasi(pop=pop, gen=gen, pc=pc, pm=pm, elit=int(elit), seleksi=seleksi,
                  crossover=crossover, adaptif=adaptif,
                  repair_prob=0.1 if repair else 0.0, repair_elit=repair,
                  imigran=0.05 if imigran else 0.0, lokal=lokal,
                  bobot=Bobot(w_hard, w_gap, w_pref, w_minor))

# ------------------------------------------------------------------ jalankan
if st.button("Jalankan AG", type="primary"):
    hasil = []
    bar = st.progress(0.0, text="Memulai ...")
    for k in range(int(runs)):
        def lapor(g, hist, k=k):
            if g % 10 == 0:
                bar.progress((k + g / cfg.gen) / int(runs),
                             text=f"Run {k + 1}/{int(runs)} - generasi {g}/{cfg.gen} - "
                                  f"pelanggaran keras terbaik {hist['best_hard'][-1]}")
        hasil.append(jalankan_ga(masalah, int(seed) + k, cfg, callback=lapor))
    bar.empty()
    st.session_state["hasil"] = hasil
    st.session_state["masalah"] = masalah

if "hasil" in st.session_state:
    hasil, m = st.session_state["hasil"], st.session_state["masalah"]
    terbaik = min(hasil, key=lambda x: (x["hard"], x["skor"]))
    c = st.columns(4)
    c[0].metric("Run valid", f"{sum(r['valid'] for r in hasil)} / {len(hasil)}")
    c[1].metric("Pelanggaran keras (terbaik)", terbaik["hard"])
    c[2].metric("Penalti lunak (terbaik)", f"{terbaik['soft']:.0f}")
    gv = [r["generasi_valid_pertama"] for r in hasil if r["generasi_valid_pertama"] is not None]
    c[3].metric("Generasi valid pertama (rata-rata)", f"{sum(gv) / len(gv):.1f}" if gv else "-")

    tab1, tab2, tab3, tab4 = st.tabs(["Jadwal", "Konvergensi", "Validasi", "Ringkasan run"])
    grid, detail = buat_tabel(m, terbaik["S"], terbaik["R"])
    with tab1:
        st.subheader(f"Jadwal terbaik (seed {terbaik['seed']})")
        st.dataframe(grid, width="stretch")
        st.dataframe(detail, width="stretch", hide_index=True)
        ringkas = pd.DataFrame([{k: v for k, v in r.items() if k not in ("S", "R", "riwayat")}
                                for r in hasil])
        d1, d2 = st.columns(2)
        d1.download_button("Unduh Excel (jadwal + validasi)",
                           excel_bytes(m, terbaik["S"], terbaik["R"], ringkas),
                           file_name="jadwal_terbaik.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("Unduh CSV (detail)", detail.to_csv(index=False).encode("utf-8-sig"),
                           file_name="jadwal_terbaik_detail.csv", mime="text/csv")
    with tab2:
        st.pyplot(gambar_konvergensi(hasil, terbaik))
    with tab3:
        st.dataframe(tabel_validasi(m, terbaik["S"], terbaik["R"]), hide_index=True)
    with tab4:
        st.dataframe(ringkas, hide_index=True)
else:
    st.info("Atur parameter di sidebar lalu klik **Jalankan AG**.")
