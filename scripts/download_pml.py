#!/usr/bin/env python3
"""Descarga el PML horario de los nueve nodos de Monclova desde el SW-PML de CENACE.

    python scripts/download_pml.py      # MDA y MTR 2024-01-01..2025-06-30 -> data/raw/pml_monclova.csv.gz (~5 min)
    python scripts/download_pml.py --start 2025-07-01 --end 2026-06-30 --procesos MDA \
        --out data/raw/pml_monclova_mda_fuera_de_muestra.csv.gz        # año de validación fuera de muestra

Solo usa la biblioteca estándar; opciones en ``python scripts/download_pml.py --help``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pml.extract import main  # noqa: E402

if __name__ == "__main__":
    main()
