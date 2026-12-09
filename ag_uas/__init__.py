"""Optimasi penjadwalan kuliah dengan Algoritma Genetika (UAS) - Kelompok 6."""
from .masalah import Masalah
from .evaluasi import Bobot, evaluasi, rincian
from .ag import Konfigurasi, jalankan_ga

__all__ = ["Masalah", "Bobot", "evaluasi", "rincian", "Konfigurasi", "jalankan_ga"]
