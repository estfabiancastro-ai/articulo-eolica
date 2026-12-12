"""Configuración central del experimento. Cambia aquí rutas, series y parámetros."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
TAB_DIR = ROOT / "paper" / "tables"

# --- Datos -----------------------------------------------------------------
# Kaggle "Wind Power Generation Data" (jorgesandoval/wind-power-generation):
# generación eólica cada 15 min de los 4 operadores de transmisión (TSO) de Alemania.
# Cada CSV: columna Date (dd/mm/aaaa) + 96 columnas 00:00:00 ... 23:45:00.
TSOS = {                     # archivo -> nombre corto para tablas y figuras
    "TenneTTSO": "TenneT",
    "50Hertz": "50Hertz",
    "Amprion": "Amprion",
    "TransnetBW": "TransnetBW",
}
MAIN_TSO = "TenneT"          # región usada en las figuras de detalle

# Limpieza: filtro de Hampel sobre la serie de 15 min
HAMPEL_WINDOW = 9            # puntos (±1 h)
HAMPEL_K = 6.0               # umbral en desviaciones robustas (MAD escalada)

RESAMPLE = "h"               # resolución de modelado: promedio horario
SEASONAL_PERIOD = 24         # ciclo diario
HORIZON = 24                 # pronóstico del día siguiente: h = 1..24

# --- Partición -------------------------------------------------------------
TEST_DAYS = 60               # últimos 60 días para prueba (1440 h); orígenes diarios a las 00:00

# --- Búsqueda de órdenes por AIC -------------------------------------------
P_RANGE = range(0, 4)
Q_RANGE = range(0, 4)
SEASONAL_PQ = range(0, 2)    # P y Q estacionales
SEASONAL_STRENGTH_D = 0.64   # D=1 si la fuerza estacional F_s supera este umbral
N_JOBS = -2                  # núcleos para la rejilla (joblib); -2 = todos menos uno

REPORT_H = (1, 6, 12, 24)    # horizontes reportados en tablas (además del promedio 1-24 h)

# --- LSTM (modelo principal, requiere PyTorch) --------------------------------
VAL_FRAC = 0.10              # últimos 10 % del entrenamiento -> validación (parada temprana)
LSTM_LOOKBACK = 48           # ventana de entrada principal (h)
LSTM_ABLATION = (24, 48, 72) # ventanas de la ablación
LSTM_HIDDEN = 64
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_BATCH = 128
LSTM_EPOCHS = 300
LSTM_PATIENCE = 20
LSTM_LR = 1e-3
LSTM_SEEDS = (0, 1, 2, 3, 4) # se reporta media ± desv. est. entre semillas
LSTM_RESIDUAL = False        # True: pronostica el cambio respecto al último valor observado
LSTM_CALENDAR = True         # True: añade sen/cos de la hora del día a cada paso de entrada
LSTM_MULTIREGION = False     # True: la entrada incluye también las otras 3 regiones

# --- Bootstrap por bloques de días (IC del SS) --------------------------------
BOOT_N = 2000                # réplicas
BOOT_BLOCK_DAYS = 5          # longitud del bloque (días consecutivos)
BOOT_SEED = 123
