"""Análisis exploratorio: descriptivos, estacionariedad (ADF/KPSS), fuerza estacional (STL),
perfiles diario/mensual y ACF/PACF."""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from . import config as C

COLORS = {"TenneT": "#1a1a1a", "50Hertz": "#2b6cb0", "Amprion": "#c05621", "TransnetBW": "#6e6e6e"}
# estilo por región, legible en blanco y negro
TSO_STYLE = {"TenneT": dict(ls="-", marker="o"), "50Hertz": dict(ls="--", marker="s"),
             "Amprion": dict(ls="-.", marker="^"), "TransnetBW": dict(ls=":", marker="D")}


def _tline(ax, x, y, name, markevery=None, **kw):
    st = TSO_STYLE[name]
    return ax.plot(x, y, color=COLORS[name], ls=st["ls"], marker=st["marker"], mfc="white",
                   mec=COLORS[name], ms=3, markevery=markevery, lw=1.1, label=name, **kw)


def _save(fig, fname):
    from .evaluate import comma_axes
    comma_axes(fig)
    fig.savefig(C.FIG_DIR / fname)
    plt.close(fig)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


def stationarity(y, alpha=0.05):
    """ADF (H0: raíz unitaria) y KPSS (H0: estacionariedad) en nivel y primera diferencia.
    d=0 si en nivel ADF rechaza y KPSS no rechaza; si no, d=1."""
    out = {}
    for tag, s in [("nivel", y), ("dif", y.diff().dropna())]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf = adfuller(s, autolag="AIC")
            kp = kpss(s, regression="c", nlags="auto")
        out[f"ADF {tag}"], out[f"pADF {tag}"] = adf[0], adf[1]
        out[f"KPSS {tag}"], out[f"pKPSS {tag}"] = kp[0], kp[1]
    out["d"] = 0 if (out["pADF nivel"] < alpha and out["pKPSS nivel"] > alpha) else 1
    return out


def seasonal_strength(y, period=None):
    """F_s = max(0, 1 - Var(R)/Var(S+R)) a partir de STL (Hyndman y Athanasopoulos, 2021)."""
    res = STL(y, period=period or C.SEASONAL_PERIOD, robust=True).fit()
    return max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid))


def descriptive(series, n_out):
    rows = {}
    for name, y in series.items():
        d = y.describe()
        rows[name] = {"Media": d["mean"], "Desv. est.": d["std"], "Mín.": d["min"],
                      "Mediana": d["50%"], "Máx.": d["max"],
                      "CV": d["std"] / d["mean"], "Atípicos corregidos": n_out[name]}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------- figuras ---
def plot_series(series, test_start, fname="serie.pdf"):
    fig, axes = plt.subplots(len(series), 1, figsize=(7, 4.6), sharex=True)
    for ax, (name, y) in zip(axes, series.items()):
        ax.plot(y.index, y.values, lw=0.35, color="0.15")
        ax.axvline(test_start, color="#c53030", ls="--", lw=0.9)
        ax.set_ylabel(name, fontsize=8)
        _style(ax)
    axes[0].text(test_start, axes[0].get_ylim()[1] * 0.92, "  prueba", color="#c53030", fontsize=7)
    fig.supylabel("Potencia media horaria", fontsize=8)
    fig.tight_layout(); _save(fig, fname)


def plot_profiles(series, fname="perfiles.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4))
    for name, y in series.items():
        z = y / y.mean()
        _tline(axes[0], range(24), z.groupby(z.index.hour).mean().values, name, markevery=3)
        m = z.resample("MS").mean()
        _tline(axes[1], m.index, m.values, name)
    axes[0].set_xlabel("Hora del día", fontsize=8); axes[0].set_xticks(range(0, 24, 4))
    axes[0].set_ylabel("Potencia / media", fontsize=8)
    axes[0].set_title("(a) Perfil diario medio", fontsize=8)
    axes[1].set_title("(b) Media mensual", fontsize=8)
    axes[1].tick_params(axis="x", rotation=45)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=3)
    for a in axes:
        _style(a)
    fig.tight_layout(rect=(0, 0, 1, 0.9)); _save(fig, fname)


def plot_acf_pacf(series, d_by, lags=72, fname="acf_pacf.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for name, y in series.items():
        s = y.diff().dropna() if d_by[name] else y
        a = acf(s, nlags=lags)[1:]
        p = pacf(s, nlags=lags, method="ywm")[1:]
        _tline(axes[0], range(1, lags + 1), a, name, markevery=6)
        _tline(axes[1], range(1, lags + 1), p, name, markevery=6)
    n = len(next(iter(series.values())))
    for ax, t in zip(axes, ["ACF", "PACF"]):
        ax.axhline(0, color="k", lw=0.5)
        ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color="0.85")
        for k in (24, 48, 72):
            ax.axvline(k, color="0.6", ls=":", lw=0.7)
        ax.set_title(t, fontsize=8); ax.set_xlabel("Rezago (h)", fontsize=8)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=6.5, handlelength=3)
    fig.tight_layout(); _save(fig, fname)
