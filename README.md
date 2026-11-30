# PML Monclova: pronóstico día en adelanto

Pipeline reproducible para pronosticar el **Precio Marginal Local (PML)** horario de los nueve NodosP de la zona de
carga Monclova (CENACE): los 24 precios del Mercado del Día en Adelanto (MDA) del día D, emitidos en D-1, para cada
nodo. Los modelos se desarrollan con datos del 2024-01-01 al 2025-06-30 y se validan, sin cambios, en los doce meses
siguientes.

Nodos: `06AEO-115 06AHM-400 06FRO-115 06GRA-115 06MON-115 06MON-230 06RGS-115 06TKS-115 06XOC-115`

## Resultados

**Pronóstico** (MDA, día en adelanto, 6 folds mensuales). Los modelos se eligen con ene–mar 2025 y se confirman en
el holdout abr–jun 2025.

| Modelo | MAE holdout ($/MWh) | RMSE | MASE | Mejora vs naive semanal |
|---|---:|---:|---:|---:|
| **Ensamble (MSTL + Ridge + LightGBM)** | **127.9** | **222.3** | **0.26** | **+38.1%** |
| LightGBM (global) | 133.9 | 229.3 | 0.27 | +35.2% |
| Ridge (global) | 134.0 | 226.5 | 0.27 | +35.2% |
| MSTL | 152.6 | 247.9 | 0.31 | +26.1% |
| Naive D-1 | 168.2 | 284.7 | 0.34 | +18.6% |
| Naive D-7 | 206.6 | 337.2 | 0.41 | – |

- **Modelo elegido: el ensamble de promedio simple.** Queda primero en validación y en cada uno de los folds.
- **Significancia:** en el holdout supera con significancia del 5% (prueba de Diebold-Mariano con varianza HAC) a
  MSTL, Ridge y los dos baselines. No es significativamente mejor que LightGBM solo (p = 0.07).
- **Intervalos:** los intervalos P10–P90, obtenidos con modelos cuantílicos de LightGBM conformalizados, cubren el
  86% de los casos frente a una meta del 80%.

**Validación fuera de muestra** (jul 2025 – jun 2026). El diseño elegido se congela y se evalúa en el año siguiente
con el mismo protocolo: reentrenamiento mensual con toda la historia disponible y pronóstico del mes siguiente.

| Modelo | MAE ($/MWh) | RMSE | Mejora vs naive semanal |
|---|---:|---:|---:|
| **Ensamble** | **97.8** | **190.4** | **+43.7%** |
| LightGBM | 100.1 | 215.4 | +42.4% |
| Ridge | 109.7 | 205.1 | +36.8% |
| Naive D-1 | 119.1 | 228.0 | +31.5% |
| MSTL | 123.8 | 222.0 | +28.7% |
| Naive D-7 | 173.7 | 358.8 | – |

- **La ventaja se sostiene en datos nuevos:** +43.7% frente al naive semanal, en línea con el +38.1% del holdout. El
  MAE absoluto es menor porque el año fue más estable (precio máximo de ≈ 3,700 $/MWh frente a ≈ 26,000 en 2024),
  así que la mejora relativa es la cifra comparable.
- **Robustez del ensamble:** supera con significancia a todos los modelos salvo a LightGBM (p = 0.59). LightGBM gana
  8 de los 12 meses, pero en enero de 2026, el mes más volátil, su MAE sube a 254 y el ensamble lo contiene en 195.
  El ensamble no mejora el promedio; reduce el riesgo en los meses difíciles.
- **Intervalos:** la cobertura P10–P90 es de 80.0%, igual a la meta.
- **Error por hora:** se concentra en el pico de las 20–21 h (≈ 250–265 $/MWh frente a ≈ 55–70 en la madrugada).

Las tablas completas están en [`reports/tablas/`](reports/tablas), las figuras en
[`reports/figuras/`](reports/figuras) y la narrativa en [`notebooks/`](notebooks).

## Inicio rápido

```bash
pip install -e ".[dev]"     # Python >= 3.10
make run                    # pipeline completo -> reports/ (~15 min con 4 CPUs)
make notebooks              # ejecuta los notebooks narrativos
make test                   # pruebas unitarias + prueba de punta a punta
```

Los extractos crudos están versionados, así que los resultados se reproducen sin acceso a la red:
`data/raw/pml_monclova.csv.gz` (MDA y MTR 2024-01 a 2025-06, 236,304 filas) y
`data/raw/pml_monclova_mda_fuera_de_muestra.csv.gz` (MDA 2025-07 a 2026-06, 78,840 filas). Para volver a
descargarlos de CENACE:

```bash
make data                   # = scripts/download_pml.py para ambos periodos (~8 min, solo biblioteca estándar)
```

## Extracción de datos

`src/pml/extract.py` es un cliente del servicio REST público SW-PML de CENACE.

| Restricción de la API | Manejo |
|---|---|
| 1–20 nodos por llamada | los nueve nodos en una sola llamada |
| 1–7 días de operación por llamada | paginación en ventanas de 7 días (79 llamadas por mercado) |
| Disponibilidad: MDA en D-1, MTR en D+7 | incorporada al protocolo de pronóstico (`info_lag_days`) |
| 204 / 401 / 404 y fallas transitorias | el 204 se trata como vacío; 401 y 404 generan errores explícitos; los 5xx y errores de red se reintentan con backoff exponencial y jitter |
| Uso responsable | rate limit del lado del cliente; caché opcional de respuestas crudas para reanudar descargas |

Validaciones de datos:

- La malla horaria está completa, sin huecos ni duplicados.
- La identidad contable `pml = pml_ene + pml_per + pml_cng` se cumple exactamente.
- Las horas imputadas quedan marcadas explícitamente.

## Metodología

**Pronóstico**
- **Sin fuga de información.** Toda variable de precio usa información hasta D-L, con L = 1 para el MDA y L = 8
  para el MTR. Una prueba unitaria lo verifica.
- **Variables:**
  - rezagos de la misma hora en D-1, D-2, D-7 y D-14;
  - media y desviación estándar de 7 días a la misma hora;
  - máximo, mínimo, media y última hora del día;
  - promedio de la zona y diferencial del nodo;
  - componentes del MDA;
  - calendario y días festivos de México.
- **Transformación del objetivo:** `asinh((y − mediana)/MAD)` robusta por nodo. Los precios tienen colas muy
  pesadas (p99 ≈ 5,600 $/MWh, máximo 26,000 $/MWh), y esta transformación estabiliza el entrenamiento sin
  descartar los picos.
- **Modelos globales:** un solo Ridge y un solo LightGBM para los nueve nodos. Los nodos están prácticamente
  perfectamente correlacionados, así que entrenarlos juntos multiplica el tamaño efectivo de la muestra.
- **Validación:** rolling-origin con reentrenamiento mensual. La selección y el reporte final usan periodos
  distintos. MAE y MASE guían la selección, porque el RMSE lo dominan unos cuantos picos y el MAPE no está definido
  cerca de cero.

**Validación fuera de muestra**
- Ninguna decisión (modelos, variables, hiperparámetros, ensamble) se toma con jul 2025 – jun 2026. Ese año solo
  mide lo que se habría obtenido al operar el modelo desde julio de 2025.

## Estructura del repositorio

```
configs/config.yaml        nodos, fechas, modelos, folds, periodo fuera de muestra (configuración única)
data/raw/                  extractos crudos versionados
src/pml/
  extract.py               cliente y CLI del SW-PML
  data.py                  limpieza, malla horaria, reporte de calidad, unión del año fuera de muestra
  features.py              variables sin fuga, escalador asinh robusto
  forecast/                ml.py (Ridge, LightGBM), stats.py (MSTL), backtest.py (folds, métricas, prueba DM)
  evaluation.py            métricas puntuales y de intervalos; Diebold-Mariano
  plots.py, pipeline.py    figuras; punto de entrada (python -m pml.pipeline {data|forecast|out_of_sample|all})
notebooks/                 01 datos y EDA · 02 pronóstico y validación fuera de muestra
reports/                   tablas (csv + md) y figuras generadas
tests/                     pruebas unitarias y de punta a punta (datos sintéticos)
```

## Puesta en producción

| Aspecto | Diseño |
|---|---|
| Programación | Job diario a las 07:00 hora local: extrae el MDA publicado, valida los datos y publica el pronóstico de D+1 con sus intervalos P10–P90 |
| Reentrenamiento | Mensual con ventana expansiva, igual que en el backtest; artefactos versionados por fecha de corte |
| Monitoreo | MAE móvil de 7 días frente al naive semanal; se reentrena y se alerta si la mejora es negativa 3 días seguidos; se da seguimiento a la cobertura de los intervalos |
| Alertas | Aviso al equipo si falla la extracción, si los datos no pasan las validaciones o si se degrada el desempeño |
| Calidad de datos | Reglas deterministas (malla horaria completa, identidad de componentes) que detienen el pipeline antes de modelar |

## Siguientes pasos

- **Modelar los picos explícitamente:** la mayor parte del error restante está en la hora pico de las 20–21 h y en
  episodios de escasez. Un clasificador de probabilidad de pico combinado con un modelo de magnitud condicional
  atacaría directamente ese error.
- **Acercar los resultados a los analistas:** exponer los pronósticos y sus intervalos en una API o un tablero
  pequeño, con el seguimiento del error frente a los baselines.
