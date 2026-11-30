"""Genera los notebooks narrativos. La lógica vive en src/pml; los notebooks leen los artefactos de reports/.

    python scripts/build_notebooks.py && make notebooks
"""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import json, sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from pml.config import load_config
from pml.data import load_data, wide
cfg = load_config(ROOT / "configs" / "config.yaml")
TAB, FIG = ROOT / "reports" / "tablas", ROOT / "reports" / "figuras"
pd.set_option("display.float_format", "{:,.2f}".format)
raw, tidy = load_data(cfg)"""


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[3:].strip()) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
                for c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


NOTEBOOKS = {
"01_datos_y_eda.ipynb": [
"""md:
# 01 · Extracción, calidad de datos y EDA

Se trabaja con el PML horario de los nueve nodos de la zona de carga Monclova, en el Mercado del Día en Adelanto
(MDA) y en el Mercado de Tiempo Real (MTR), con sus componentes de energía, pérdidas y congestión. Los datos vienen
del servicio SW-PML de CENACE y cubren del 2024-01-01 al 2025-06-30.

**Extracción** (`src/pml/extract.py`, `make data`):

- La API acepta como máximo 20 nodos y 7 días por llamada. Por eso los nueve nodos van en una sola llamada y el
  periodo se pagina en ventanas de 7 días (79 llamadas por mercado).
- El cliente aplica un rate limit propio y reintenta con backoff exponencial y jitter ante errores 5xx o de red.
- Los códigos 401 y 404 generan un error explícito, y el 204 se trata como respuesta vacía.
- Interpreta respuestas JSON o XML y puede guardar en caché las respuestas crudas para reanudar una descarga.
""",
SETUP,
"""md:## Calidad de datos""",
"""pd.read_csv(TAB / "calidad_datos.csv", index_col=[0, 1])""",
"""gap = (tidy.pml - tidy.pml_ene - tidy.pml_per - tidy.pml_cng).abs()
print(f"Filas: {len(raw):,} | horas imputadas: {int(tidy.imputed.sum())} | máx |pml - (ene+per+cng)|: {gap.max():.2f} $/MWh")""",
"""md:## Dinámica de precios""",
"""display(Image(FIG / "eda_MDA_series.png")); display(Image(FIG / "eda_MTR_series.png"))""",
"""display(Image(FIG / "eda_MDA_hora_dia.png"))""",
"""md:## Colas pesadas""",
"""from scipy import stats
rows = []
for m in cfg["data"]["markets"]:
    W = wide(tidy, m)
    for n in W:
        x = W[n]
        rows.append({"mercado": m, "nodo": n, "media": x.mean(), "mediana": x.median(), "p99": x.quantile(.99),
                     "máximo": x.max(), "asimetría": stats.skew(x), "curtosis_exceso": stats.kurtosis(x),
                     "%_negativos": 100 * (x < 0).mean()})
pd.DataFrame(rows).set_index(["mercado", "nodo"])""",
"""md:## Dependencia temporal""",
"""from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
z = np.arcsinh(wide(tidy, "MDA").mean(axis=1) / 100)
fig, ax = plt.subplots(1, 2, figsize=(12, 3))
plot_acf(z, lags=24 * 8, ax=ax[0], title="Autocorrelación"); plot_pacf(z, lags=72, ax=ax[1], method="ywm", title="Autocorrelación parcial")
plt.show()""",
"""md:## Estructura entre nodos""",
"""C = wide(tidy, "MDA").corr()
print("Correlación mínima entre pares de nodos (MDA):", round(C.values.min(), 5))
share = tidy.groupby(["market", "node"])[["pml_ene", "pml_per", "pml_cng"]].agg(lambda s: s.abs().mean())
share = share.div(share.sum(axis=1), axis=0).mul(100).round(1)
share.columns = ["energía %", "pérdidas %", "congestión %"]
share.rename_axis(["mercado", "nodo"])""",
"""M, R = wide(tidy, "MDA"), wide(tidy, "MTR")
spread = (R - M).mean(axis=1)
fig, ax = plt.subplots(figsize=(12, 3)); spread.resample("D").mean().plot(ax=ax); ax.axhline(0, c="k", lw=.5)
ax.set_title("Diferencial diario promedio MTR - MDA ($/MWh)"); plt.show()
print("corr(MDA, MTR):", round(M.mean(axis=1).corr(R.mean(axis=1)), 3))""",
"""md:
## Implicaciones para el modelado

1. **Precios extremos y asimétricos.** Los modelos se entrenan sobre `asinh((y − mediana)/MAD)` y se seleccionan
   con MAE/MASE en lugar de RMSE o MAPE (el MAPE no está definido cerca de cero ni con precios negativos).
2. **Fuerte memoria diaria y semanal.** Las variables son rezagos de la misma hora en D-1, D-2, D-7 y D-14, más
   estadísticos diarios.
3. **Los nodos se mueven juntos y sus diferencias vienen de pérdidas y congestión.** Se usa un modelo global para
   todos los nodos, con el nodo y variables de zona como predictores.
4. **El tiempo real es más ruidoso que el día en adelanto** y se publica hasta D+7. El pronóstico se hace sobre el
   MDA, que es el precio con el que el analista decide el día anterior.
""",
],
"02_pronostico.ipynb": [
"""md:
# 02 · Pronóstico día en adelanto (camino B)

**Tarea:** en el día D-1, pronosticar los 24 PML horarios del MDA del día D para cada nodo.

**Sin fuga de información:** toda variable de precio usa información hasta D-1. Para el MTR el rezago sería D-8,
porque se publica en D+7. El código admite ambos casos mediante `info_lag_days`.

**Backtest:** rolling-origin con ventana expansiva, reentrenamiento mensual y seis folds (ene–jun 2025). El periodo
ene–mar sirve para **elegir** el modelo y abr–jun es un **holdout** intacto que sirve para **confirmarlo**.

| Modelo | Por qué está en la comparación |
|---|---|
| `naive_d1`, `naive_d7` | Baselines de referencia; el MASE se escala con el naive semanal |
| `mstl` | Referencia estadística clásica: descomposición estacional diaria + semanal con tendencia ETS, por nodo |
| `ridge` | Autorregresión lineal regularizada con las mismas variables que el boosting (estilo LEAR) |
| `lightgbm` | Gradient boosting global para los nueve nodos, pérdida L1, con modelos cuantílicos P10/P90 |
| `ensamble` | Promedio simple de MSTL, Ridge y LightGBM |
""",
SETUP,
"""resumen = json.loads((TAB / "pronostico_resumen.json").read_text()); resumen""",
"""md:## Comparación de modelos""",
"""val = pd.read_csv(TAB / "pronostico_validacion.csv", index_col=0)
hold = pd.read_csv(TAB / "pronostico_holdout.csv", index_col=0)
display(Markdown("**Validación (ene–mar 2025)**")); display(val)
display(Markdown("**Holdout (abr–jun 2025)**")); display(hold)
display(Image(FIG / "pronostico_mae_por_modelo.png"))""",
"""md:## ¿La diferencia es significativa? Diebold-Mariano en el holdout""",
"""pd.read_csv(TAB / "pronostico_diebold_mariano.csv", index_col=0)""",
"""md:## Estabilidad por nodo, hora y fold""",
"""display(Image(FIG / "pronostico_mae_nodo_modelo.png"))
bh = pd.read_csv(TAB / "pronostico_por_hora.csv", index_col=0)
ax = bh.plot(figsize=(10, 3), marker="o", ms=3); ax.set_ylabel("MAE ($/MWh)"); ax.set_title("MAE del holdout por hora"); plt.show()
pd.read_csv(TAB / "pronostico_por_fold.csv", index_col=0)""",
"""md:## Intervalos de predicción y costo computacional""",
"""display(pd.read_csv(TAB / "pronostico_intervalos.csv", index_col=0)); display(pd.read_csv(TAB / "pronostico_tiempos.csv", index_col=0))""",
"""md:## Pronóstico vs real en cada nodo""",
"""for n in cfg["data"]["nodes"]:
    display(Image(FIG / f"pronostico_{n}.png"))""",
"""md:
## Validación fuera de muestra (jul 2025 – jun 2026)

El diseño elegido (modelos, variables, hiperparámetros y ensamble) se congela y se evalúa en los doce meses
posteriores al periodo del reto, con el mismo protocolo: cada mes se reentrena con toda la historia disponible y se
pronostica el mes siguiente. Ninguna decisión se tomó con este periodo, así que mide lo que se habría obtenido al
operar el modelo desde julio de 2025.
""",
"""oos = pd.read_csv(TAB / "fuera_de_muestra.csv", index_col=0)
display(oos); display(pd.read_csv(TAB / "fuera_de_muestra_diebold_mariano.csv", index_col=0))
display(pd.read_csv(TAB / "fuera_de_muestra_intervalos.csv", index_col=0))""",
"""display(Image(FIG / "fuera_de_muestra_mae_mensual.png"))
pd.read_csv(TAB / "fuera_de_muestra_por_mes.csv", index_col=0)""",
],
}

if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    for old in NB.glob("*.ipynb"):
        old.unlink()
    for name, cells in NOTEBOOKS.items():
        nbf.write(notebook(cells), NB / name)
        print("generado", name)
