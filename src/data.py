"""Carga, limpieza (Hampel) y partición de las series de los TSO alemanes."""
import numpy as np
import pandas as pd

from . import config as C


def load_raw(stem):
    """Lee un CSV ancho (día x 96 cuartos de hora) y devuelve una serie de 15 min."""
    df = pd.read_csv(C.DATA_DIR / f"{stem}.csv", encoding="utf-8-sig")
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)   # ¡formato dd/mm/aaaa!
    long = df.melt(id_vars="Date", var_name="hora", value_name="y")
    long.index = long["Date"] + pd.to_timedelta(long["hora"])
    s = long["y"].astype(float).sort_index()
    s = s[~s.index.duplicated()].asfreq("15min")
    return s


def hampel(s, window=None, k=None):
    """Filtro de Hampel: reemplaza por la mediana móvil los puntos que se alejan
    más de k desviaciones robustas (1.4826·MAD). Devuelve (serie_limpia, n_corregidos)."""
    window = window or C.HAMPEL_WINDOW
    k = k or C.HAMPEL_K
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median()
    # piso para el umbral: evita marcar ruido normal en tramos casi constantes
    floor = 0.25 * s.quantile(0.99)
    out = (s - med).abs() > np.maximum(k * 1.4826 * mad, floor)
    clean = s.where(~out, med)
    return clean, int(out.sum())


def load_series(stem):
    """Serie horaria limpia (MW promedio de la hora) + nº de valores corregidos."""
    raw = load_raw(stem)
    clean, n_out = hampel(raw.interpolate(limit_direction="both"))
    y = clean.resample(C.RESAMPLE).mean().asfreq(C.RESAMPLE)
    y.name = C.TSOS[stem]
    return y, n_out, raw


def train_test_split(y):
    n = C.TEST_DAYS * 24
    return y.iloc[:-n], y.iloc[-n:]
