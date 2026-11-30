PY ?= python

install:   ## instala el paquete y herramientas de desarrollo
	$(PY) -m pip install -e ".[dev]"

data:      ## vuelve a descargar los extractos crudos de la API de CENACE (~8 min)
	$(PY) scripts/download_pml.py
	$(PY) scripts/download_pml.py --start 2025-07-01 --end 2026-06-30 --procesos MDA \
		--out data/raw/pml_monclova_mda_fuera_de_muestra.csv.gz

run:       ## pipeline completo: calidad/EDA, pronóstico, validación fuera de muestra -> reports/
	$(PY) -m pml.pipeline all

notebooks: ## ejecuta los notebooks narrativos
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	$(PY) -m pytest -q

.PHONY: install data run notebooks test
