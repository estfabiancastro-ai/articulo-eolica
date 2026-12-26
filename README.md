# Artículo: pronóstico horario de generación eólica a 24 h con LSTM (vs ARIMA/SARIMA)

Parte de la revisión del notebook de Kaggle *TIME SERIES FORECASTING-ARIMA* (mrinalchandramishra).
Modelo principal: LSTM de salida directa de 24 h; líneas base: persistencia, persistencia
estacional, ARIMA y SARIMA (rejilla AIC). Evaluación con origen móvil diario, 5 semillas y
prueba de Diebold-Mariano por horizonte. Destino: VIII International WWW Workshop on Wind and
Wave Energy (UCM), plantilla IEEE conference A4.

## Datos
Kaggle *Wind Power Generation Data* (`jorgesandoval/wind-power-generation`): generación eólica
cada 15 min de los 4 TSO alemanes (TenneT, 50Hertz, Amprion, TransnetBW), 23/08/2019–22/09/2020.
Coloca `TenneTTSO.csv`, `50Hertz.csv`, `Amprion.csv` y `TransnetBW.csv` en `data/raw/`.
Ojo: la columna `Date` está en formato **dd/mm/aaaa** (el notebook original la lee mal).

## Estructura
```
articulo-eolica/
├── data/raw/          <- los 4 CSV de los TSO
├── src/
│   ├── config.py      <- TODO lo configurable (partición, rejilla, hiperparámetros LSTM)
│   ├── data.py        <- lectura formato ancho -> serie, filtro de Hampel, promedio horario
│   ├── analysis.py    <- descriptivos, ADF/KPSS, fuerza estacional (STL), perfiles, ACF/PACF
│   ├── models.py      <- persistencias, ARIMA/SARIMA (AIC, append sin reestimar), LSTM (PyTorch)
│   ├── evaluate.py    <- métricas por horizonte, Diebold-Mariano, figuras, utilidades LaTeX
│   ├── variantes.py   <- estudio de variantes de la LSTM (elegida por validación)
│   ├── run_all.py     <- experimento completo
│   └── wwwe2027.py    <- Tablas II y III y Fig. 2 del artículo corto, desde results/
├── results/           <- CSV de métricas, DM, ablación, variantes, pronósticos; cachés AIC/LSTM
└── paper/             <- versión larga (main.tex, refs.bib, figures/, tables/)
    └── wwwe2027/      <- artículo corto aceptado en WWWE 2027 (main.tex, main.pdf)
```

## Ejecución
```bash
pip install -r requirements.txt          # PyTorch con GPU: ver pytorch.org
python -m src.run_all                    # todo (reutiliza la búsqueda AIC si está en results/)
python -m src.run_all --reuse            # además reutiliza las LSTM ya entrenadas
python -m src.run_all --refit-arima      # repite la búsqueda AIC (~5 min con 16 núcleos)
python -m src.wwwe2027                   # tablas y figura del artículo corto, sin reentrenar
python -m src.variantes                  # estudio de variantes de la LSTM (tabla variantes_lstm.tex)
python -m src.variantes "Hora + 4 regiones"   # entrena solo esa variante y conserva las demás
```

Los números del texto (`\nrmseLstm`, `\ssSarima`, `\testStart`, …) vienen de
`paper/tables/numeros.tex`, así que el artículo se actualiza solo al regenerar resultados.

## Correspondencia con el artículo corto (WWWE 2027)
| Elemento | Archivo |
|---|---|
| Tabla II (nRMSE y SS) | `results/wwwe2027_tabla2.csv` |
| Tabla III (Diebold-Mariano) | `results/wwwe2027_tabla3.csv` |
| Figura 2 | `paper/wwwe2027/figures/rmse_vs_horizonte.pdf` |

Los tres se regeneran con `python -m src.wwwe2027` a partir de `results/pron_24h_*.csv`.

**Nota:** `results/metricas.csv`, `results/pron_1h_*.csv` y `results/pron_dia_*.csv` no los genera
el código actual ni se usan en el artículo; no deben compararse con sus resultados.
