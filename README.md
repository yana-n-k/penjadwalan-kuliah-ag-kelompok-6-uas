# Optimasi Penjadwalan Kuliah dengan Algoritma Genetika (UAS) - Kelompok 6

AG ditulis sendiri (tanpa DEAP/PyGAD). Library yang dipakai: NumPy, Pandas, SciPy, Matplotlib, OpenPyXL, Streamlit.

## Struktur
```
data/                 CSV masukan (matakuliah, dosen, ruang, slot_waktu, konflik_dpna, preferensi_dosen)
ag_uas/masalah.py     pemodelan: baca data, matriks kendala (slot beririsan, kelompok, DPNA, ...)
ag_uas/evaluasi.py    fungsi fitness berbobot (vektorisasi seluruh populasi)
ag_uas/operator_ag.py seleksi, crossover, mutasi, mutasi adaptif, repair, pencarian lokal
ag_uas/ag.py          loop evolusi + konfigurasi
ag_uas/pembanding.py  AG versi UTS, Hill Climbing, Simulated Annealing, Greedy
ag_uas/keluaran.py    tabel jadwal, ekspor CSV/Excel, grafik konvergensi
run_ag.py             jalankan AG dari terminal
eksperimen.py         tuning parameter, ablasi, perbandingan metode + uji statistik
app.py                aplikasi Streamlit
tests/                unit test (python -m pytest -q)
hasil/                keluaran run_ag.py (jadwal terbaik, validasi, konvergensi)
hasil_eksperimen/     hasil eksperimen lengkap (tuning, ablasi, 30 run perbandingan, uji statistik)
```

## Menjalankan
```bash
git clone https://github.com/yana-n-k/penjadwalan-kuliah-ag-kelompok-6-uas.git
cd penjadwalan-kuliah-ag-kelompok-6-uas
pip install -r requirements.txt
python run_ag.py --data data --runs 10 --gen 300 --pop 200   # keluaran di hasil/ (pop 200 = konfigurasi terbaik)
streamlit run app.py                                       # aplikasi
python -m pytest -q                                        # unit test
python eksperimen.py --mode semua --proses 4               # eksperimen lengkap (30 run konfigurasi terbaik)
python eksperimen.py --mode semua --cepat                  # versi ringkas untuk uji coba
```
Mode eksperimen lain: `--mode tuning | grid | ablasi | final`. Seed tetap (1000+ untuk tuning, 2000+ untuk final) sehingga hasil dapat direproduksi. Eksperimen penuh memakan waktu puluhan menit; bila terputus, jalankan ulang perintah yang sama dan progres dilanjutkan (opsi `--batas-detik` untuk berhenti rapi).

## Pemodelan
- **Gen** = (slot, ruang) satu kelas; **kromosom** = array integer slot (n) dan ruang (n), n = jumlah kelas (90).
  Dipilih encoding integer langsung karena kendala berlaku per-kelas dan mudah divektorisasi.
- **Kendala keras** (tiap pelanggaran = 1): dosen ganda, ruang ganda, kelompok mahasiswa bentrok,
  mahasiswa bersama (konflik DPNA > 3 orang), kapasitas ruang, slot terblokir (Jumatan 11.00-12.50),
  kelas A/B satu mata kuliah harus sejadwal.
  "Bentrok" dihitung berdasarkan **irisan waktu**, bukan sekadar ID slot yang sama, sehingga
  S03 (12:00-14:30) dan S04 (12:50-15:20) pada hari yang sama otomatis dianggap bentrok.
- **Kendala lunak**: (1) jeda kosong antar kuliah satu kelompok pada hari yang sama (diukur dalam blok
  07:00 / 09:30 / 12:00-12:50 / 14:30), (2) preferensi waktu dosen (`preferensi_dosen.csv`),
  (3) konflik DPNA minor (mahasiswa bersama <= 3 orang).
- **Fitness** = 1 / (1 + biaya), biaya = 100 x (keras) + 1 x jeda + 1 x preferensi + 1 x konflik minor.
  Alasan bobot: satu pelanggaran keras (100) lebih mahal daripada seluruh penalti lunak yang masih
  tersisa pada jadwal baik (puluhan poin), sehingga AG tidak menukar kelayakan dengan kenyamanan.
  Bobot dapat diubah (`--w-hard`, dst.).

## Operator & pengembangan UAS
Dasar: inisialisasi acak, seleksi roulette dan turnamen, crossover satu titik/uniform, mutasi acak, elitisme.

Pengembangan (masing-masing dapat dimatikan untuk ablasi):
1. **Mutasi adaptif** - pm naik bertahap saat populasi stagnan, kembali normal saat membaik (`pm_maks=0.25`).
2. **Repair operator** - kelas yang paling banyak bentrok dipindah ke (slot, ruang) layak yang mengurangi bentrok.
3. **Crossover khusus domain** (`--crossover domain`) - menukar jadwal seluruh semester sekaligus.
4. **Random immigrants** - 5% populasi diganti individu acak tiap generasi.
5. **Pencarian lokal (memetic)** - individu terbaik tiap generasi diperbaiki dengan tetangga berbasis biaya total.
   Ini memberi kontribusi terbesar pada kendala lunak (lihat ablasi) dan membuat AG ini bersifat *hibrida*.

Domain-aware: inisialisasi dan mutasi hanya memilih slot yang tidak terblokir dan ruang yang kapasitasnya cukup.

## Data & asumsi
- 90 kelas dari DPNA ganjil 2026/2027 + jadwal genap 2025/2026 (MK ganda mengikuti kurikulum OBE).
- **Kapasitas ruang adalah asumsi** (batas bawah dari peserta terbanyak yang pernah ditempatkan di ruang itu pada jadwal asli).
- **Preferensi dosen adalah asumsi**: `preferensi_dosen.csv` berisi aturan umum "semua dosen menghindari slot 5 (14:30-17:00)".
  Ganti dengan data asli per dosen bila ada (kolom: `dosen_id` atau `*`, `hari_hindari`, `slot_hindari`, pisahkan dengan `;`).
- Satu dosen per kelas (koordinator di DPNA); dosen pendamping tidak dimodelkan.
- Kelas 2 SKS memakai satu slot penuh (150 menit) - penyederhanaan.
- Teori Bahasa dan Otomata A/B diasumsikan 48/49 mahasiswa (angka 95/97 di jadwal genap diduga total peserta).
- Aturan A/B sejadwal dan jendela Jumatan diwarisi dari kode UTS; keduanya bisa dimatikan (`--tanpa-paralel-ab`, `--tanpa-blokir-jumat`).

## Hasil eksperimen (folder `hasil_eksperimen/`, dijalankan dengan `python eksperimen.py --mode semua`)
Biaya = 100 x pelanggaran keras + penalti lunak (semakin kecil semakin baik). Semua run memakai 300 generasi dan seed tetap.

### 1. Penyetelan parameter (satu faktor diubah per baris, 10 run per konfigurasi)
| Konfigurasi (selain itu default) | Biaya rata-rata | Simpangan baku | Run valid | Generasi valid pertama | Waktu (dtk) |
|---|---|---|---|---|---|
| pop=200 | 2,90 | 1,60 | 100% | 4,50 | 7,29 |
| default | 3,10 | 1,79 | 100% | 4,70 | 4,47 |
| pc=0.6 | 3,30 | 1,83 | 100% | 4,50 | 4,58 |
| pop=50 | 3,70 | 2,36 | 100% | 4,50 | 3,12 |
| crossover=domain | 3,80 | 1,32 | 100% | 4,40 | 4,74 |
| pm=0.1 | 3,90 | 1,66 | 100% | 4,40 | 4,82 |
| seleksi=roulette | 3,90 | 1,52 | 100% | 4,80 | 4,82 |
| pc=0.9 | 4,10 | 1,45 | 100% | 4,90 | 4,52 |
| pm=0.01 | 4,10 | 2,02 | 100% | 5,00 | 4,47 |
| crossover=satu_titik | 4,60 | 1,96 | 100% | 4,60 | 5,11 |

Perbedaan antar konfigurasi kecil dibanding simpangan bakunya (sekitar 1,5-2,4), sehingga **tidak ada parameter yang terbukti
jauh lebih baik**; semua konfigurasi menghasilkan jadwal valid di 100% run. `pop=200` dipilih sebagai konfigurasi terbaik
(biaya rata-rata terendah), dengan konsekuensi waktu komputasi lebih lama.

### 2. Ablasi pengembangan (konfigurasi terbaik, 10 run)
| Varian | Biaya rata-rata | Simpangan baku | Run valid | Generasi valid pertama |
|---|---|---|---|---|
| AG lengkap | 2,90 | 1,60 | 100% | 4,50 |
| tanpa mutasi adaptif | 2,90 | 1,60 | 100% | 4,50 |
| tanpa random immigrants | 3,10 | 1,97 | 100% | 4,70 |
| tanpa repair | 3,50 | 1,65 | 100% | 19,90 |
| tanpa pencarian lokal | 45,80 | 7,44 | 100% | 5,90 |
| tanpa semua pengembangan | 93,60 | 85,79 | 60% | 217,83 |

- **Pencarian lokal** adalah kontributor terbesar untuk kendala lunak (biaya 45,8 tanpa vs 2,9 dengan).
- **Repair operator** mempercepat ditemukannya jadwal valid pertama (generasi 19,9 tanpa vs 4,5 dengan).
- **Mutasi adaptif** dan **random immigrants** tidak memberi perbedaan yang terukur pada data ini (mutasi adaptif menghasilkan
  angka yang sama persis, artinya anak hasil mutasi yang lebih agresif tidak pernah menjadi individu terbaik).
- Tanpa semua pengembangan, hanya 60% run yang menemukan jadwal valid.

### 3. Perbandingan metode (30 run per metode, anggaran evaluasi fitness sama, rata-rata sekitar 98.900 per run)
| Metode | Biaya rata-rata | Simpangan baku | Terbaik | Run valid | Waktu (dtk) |
|---|---|---|---|---|---|
| Hill Climbing | 0,13 | 0,35 | 0,00 | 100% | 10,85 |
| Simulated Annealing | 1,27 | 1,17 | 0,00 | 100% | 11,87 |
| AG terbaik | 3,37 | 1,75 | 0,00 | 100% | 7,97 |
| Greedy | 11,93 | 3,77 | 7,00 | 100% | 0,03 |
| AG versi UTS | 177,37 | 90,86 | 41,00 | 20% | 4,12 |

Uji statistik (acuan: AG terbaik, n = 30 per metode):

| Pembanding vs AG terbaik | Selisih biaya (pembanding - AG) | p Welch t | p Mann-Whitney (Wilcoxon rank-sum) |
|---|---|---|---|
| AG versi UTS | 174,00 | < 0,001 | < 0,001 |
| Hill Climbing | -3,23 | < 0,001 | < 0,001 |
| Simulated Annealing | -2,10 | < 0,001 | < 0,001 |
| Greedy | 8,57 | < 0,001 | < 0,001 |

**Kesimpulan:** AG versi UAS jauh lebih baik daripada AG versi UTS (biaya 3,37 vs 177,37; AG-UTS hanya valid di 20% run) dan
daripada Greedy (11,93). Namun pada data ini AG **kalah dari Hill Climbing (0,13) dan Simulated Annealing (1,27)** pada anggaran
evaluasi yang sama, dan selisihnya signifikan. Penjelasan yang masuk akal: ruang pencarian masalah ini relatif mulus bagi
pencarian lokal (tetangga = memindahkan satu kelas), sehingga metode berbasis satu solusi sangat efisien, sedangkan AG
membagi anggarannya ke seluruh populasi.

Berkas hasil lengkap: `tuning_*.csv`, `ablasi_*.csv`, `perbandingan_*.csv`, `uji_statistik.csv`, `boxplot_perbandingan.png`,
`konvergensi_perbandingan.png`, `konfigurasi_terbaik.json`.

### Jadwal terbaik
Folder `hasil/` berisi keluaran `python run_ag.py --runs 10 --pop 200` (jadwal Excel/CSV, validasi, grafik konvergensi).

## Pemetaan ke checklist UAS
- [x] Fitness berbobot + penjelasan bobot  - [x] >= 2 perbaikan operator (ada 5)  - [x] eksperimen parameter (`tuning`/`grid`, hasil di `hasil_eksperimen/`)
- [x] pembanding (AG-UTS, HC, SA, Greedy) + rata-rata, simpangan baku, waktu, uji t & Wilcoxon (Mann-Whitney)
- [x] aplikasi Streamlit

## Dokumen pengumpulan
Laporan akhir, video demo, dan slide presentasi dikumpulkan melalui Google Drive kelompok: **https://drive.google.com/drive/u/0/folders/1qhhd9Xau54QWkmSF_BwPIQ26-poqWa1A**
