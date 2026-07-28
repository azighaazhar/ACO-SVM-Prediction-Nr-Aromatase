"""Kunci grup untuk GroupKFold — mencegah struktur duplikat menyeberang antar fold.

v1 (`Fingerprinter (dirty)`) pakai StratifiedKFold biasa untuk CV internal (fitness
ACO & Bayesian tuning). Karena data ini "dirty" (belum dikanonik/dedup), 14,6% baris
di train sendiri adalah duplikat SMILES persis — StratifiedKFold bisa naruh dua baris
kembar itu di fold yang beda, jadi skor CV ikut ke-inflate (satu fold "menghafal"
jawaban dari fold lain). GroupKFold dengan grup = SMILES memaksa satu struktur selalu
utuh di satu fold saja.

Catatan: karena data masih dirty, grouping di sini berbasis SMILES MENTAH (exact
match), bukan struktur kanonik — konsisten dengan cara kebocoran train/test dihitung
di v1. Versi *clean* nanti akan grouping dari SMILES yang sudah dikanonikkan.
"""
from __future__ import annotations

import numpy as np


def build_groups(smiles):
    """Ubah kolom SMILES jadi array grup (dipakai GroupKFold `groups=`)."""
    return np.asarray(smiles, dtype=str)
