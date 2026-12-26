"""Métricas por horizonte, prueba de Diebold-Mariano, bootstrap, Ljung-Box, figuras y LaTeX.

Las figuras están pensadas para leerse en blanco y negro: cada modelo tiene un estilo de línea
y un marcador propios, y los ejes usan coma decimal.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import config as C

plt.rcParams["pdf.fonttype"] = 42   # fuentes TrueType incrustadas (requisito habitual de IEEE)

# estilo por modelo: color (sobrio), línea y marcador distintos -> legible en B/N
MODEL_STYLE = {
    "Persistencia":     dict(color="#4a4a4a", ls="--", marker="s", mfc="white"),
    "Pers. estacional": dict(color="#8c8c8c", ls=":", marker="v", mfc="white"),
    "ARIMA":            dict(color="#2b6cb0", ls="-.", marker="o", mfc="white"),
    "SARIMA":           dict(color="#c05621", ls=(0, (5, 1, 1, 1, 1, 1)), marker="^", mfc="white"),
    "LSTM":             dict(color="#1a1a1a", ls="-", marker="D", mfc="#1a1a1a"),
}
BAND = dict(facecolor="0.88", edgecolor="0.55", hatch="////", lw=0.5)
BLOCKS = {"1-6": range(1, 7), "7-24": range(7, 25)}


# ------------------------------------------------------------ formato ---
def _fmt_num(v, _pos=None):
    s = f"{v:.6g}"
    return s.replace("-", "\u2212").replace(".", ",")


def comma_axes(fig):
    """Coma decimal en los ejes numéricos (los ejes de fechas no se tocan)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(),
                          (mdates.AutoDateFormatter, mdates.ConciseDateFormatter, mdates.DateFormatter)):
                continue
            axis.set_major_formatter(mticker.FuncFormatter(_fmt_num))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7)


def _save(fig, fname):
    comma_axes(fig)
    fig.savefig(C.FIG_DIR / fname)
    plt.close(fig)


MARK_OFFSET = {"Persistencia": 0, "Pers. estacional": 1, "ARIMA": 2, "SARIMA": 1, "LSTM": 0}


def line(ax, x, y, model, markevery=3, **kw):
    """Marcadores cada `markevery` puntos, desfasados por modelo para que no se solapen."""
    st = dict(MODEL_STYLE[model])
    if isinstance(markevery, int):
        markevery = (MARK_OFFSET.get(model, 0) % markevery, markevery)
    return ax.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"],
                   mec=st["color"], ms=3.2, markevery=markevery, lw=1.1, label=model, **kw)


# --------------------------------------------------------------- métricas ---
def horizon_errors(Y, F):
    """Errores (origen x h) de un pronóstico."""
    return Y.values - F.values


def horizon_metrics(Y, F, cap):
    """MAE, RMSE y nRMSE (%) por horizonte h=1..24, por bloques ('1-6', '7-24') y en el
    promedio '1-24'. Los bloques y el promedio agregan todos los errores (origen, h)."""
    E_ = horizon_errors(Y, F)
    out = pd.DataFrame({"MAE": np.abs(E_).mean(axis=0), "RMSE": np.sqrt((E_ ** 2).mean(axis=0))},
                       index=list(Y.columns))
    for name, hs in list(BLOCKS.items()) + [("1-24", range(1, 25))]:
        e = E_[:, [h - 1 for h in hs]]
        out.loc[name] = [np.abs(e).mean(), np.sqrt((e ** 2).mean())]
    out["nRMSE"] = 100 * out["RMSE"] / cap
    return out


def dm_test(d, h=1):
    """Diebold-Mariano sobre el diferencial de pérdidas d_t, corrección de Harvey et al. (1997).
    Estadístico negativo => el primer modelo tiene menor pérdida. Devuelve (DM, p bilateral)."""
    d = np.asarray(d, float)
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dm, 2 * stats.t.sf(np.abs(dm), df=n - 1)


def dm_by_horizon(Y, F_list, F_base, horizons):
    """DM entre un modelo (lista de pronósticos, p. ej. una por semilla: se promedia su pérdida
    cuadrática) y una base. Con orígenes separados 24 h y h <= 24 los errores de un mismo h no
    se solapan, por lo que se usa varianza sin rezagos. Para '1-24' la pérdida es el error
    cuadrático medio de cada día."""
    sq = np.mean([horizon_errors(Y, F) ** 2 for F in F_list], axis=0)
    sb = horizon_errors(Y, F_base) ** 2
    d = sq - sb
    out = {h: dm_test(d[:, h - 1]) for h in horizons}
    out["1-24"] = dm_test(d.mean(axis=1))
    return out


def bootstrap_ss(Y, F_list, F_base, n_boot=None, block=None, seed=None):
    """IC del SS (1-24 h) por bootstrap de bloques móviles de días (Künsch, 1989).
    F_list: pronósticos del modelo (varias semillas -> SS medio entre semillas).
    Devuelve (SS puntual, límite inferior, límite superior) en %, IC del 95 %."""
    n_boot = n_boot or C.BOOT_N
    block = block or C.BOOT_BLOCK_DAYS
    rng = np.random.default_rng(C.BOOT_SEED if seed is None else seed)
    day_sse = np.stack([(horizon_errors(Y, F) ** 2).sum(axis=1) for F in F_list])  # (k, n_días)
    base_sse = (horizon_errors(Y, F_base) ** 2).sum(axis=1)
    n = len(base_sse)

    def ss(idx):
        return 100 * np.mean(1 - np.sqrt(day_sse[:, idx].sum(axis=1) / base_sse[idx].sum()))

    n_blocks = int(np.ceil(n / block))
    reps = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        reps[b] = ss(idx)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return ss(np.arange(n)), lo, hi


def ljung_box_p(resid, lag=24):
    return float(acorr_ljungbox(resid.dropna(), lags=[lag], return_df=True)["lb_pvalue"].iloc[0])


# --------------------------------------------------------------- figuras ---
# Fig. de nRMSE por horizonte: ARIMA y SARIMA casi coinciden, por lo que ARIMA se dibuja como
# línea ancha y clara y SARIMA encima, fina y con triángulos.
HORIZON_STYLE = {
    "Pers. estacional": dict(color="#8a8a8a", ls=":", lw=1.3, marker="v", ms=3.5, mfc="white", zorder=2),
    "Persistencia":     dict(color="#4a4a4a", ls="--", lw=1.2, marker="s", ms=3.3, mfc="white", zorder=3),
    "ARIMA":            dict(color="#6baed6", ls="-", lw=4.2, zorder=4, solid_capstyle="round"),
    "LSTM":             dict(color="#111111", ls="-", lw=1.2, marker="D", ms=3, mfc="#111111", zorder=5),
    "SARIMA":           dict(color="#b03a00", ls="-", lw=1.2, marker="^", ms=4, mfc="#b03a00", zorder=6),
}
HORIZON_OFFSET = {"Persistencia": 0, "Pers. estacional": 1, "SARIMA": 1, "LSTM": 2}


def plot_rmse_horizon(curves, lstm_sd, fname="rmse_vs_horizonte.pdf"):
    """curves: {tso: DataFrame(index=h, columns=modelo) nRMSE}; lstm_sd: {tso: desv. est.}
    Marcadores cada 3 h, desfasados por modelo."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.9), sharex=True)
    for ax, (tso, df) in zip(axes.ravel(), curves.items()):
        sd = lstm_sd[tso]
        ax.fill_between(df.index, df["LSTM"] - sd, df["LSTM"] + sd, facecolor="0.85",
                        edgecolor="none", zorder=0, label="LSTM $\\pm$1 d.e.")
        for m, st in HORIZON_STYLE.items():
            every = {} if m == "ARIMA" else dict(markevery=(HORIZON_OFFSET[m], 3))
            ax.plot(df.index, df[m], label=m, mec=st["color"], **st, **every)
        ax.set_title(tso, fontsize=9, loc="left")
        ax.set_xlim(0.4, 24.6); ax.set_xticks([1, 6, 12, 18, 24])
        ax.set_ylim(0, 16 if tso == "TransnetBW" else 19)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(4))
        ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
        _style(ax)
        ax.tick_params(labelsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("Horizonte h (horas)", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("nRMSE (%)", fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    order = [l.index(m) for m in ("Persistencia", "Pers. estacional", "ARIMA", "SARIMA", "LSTM")] + [0]
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=6,
               frameon=False, fontsize=8, handlelength=2.6, columnspacing=1.4)
    _save(fig, fname)


def _unstack(F):
    idx = pd.DatetimeIndex([o + pd.Timedelta(hours=h - 1) for o in F.index for h in F.columns])
    return pd.Series(F.values.ravel(), index=idx)


def plot_example(test, preds, name, start, days=3, lstm_band=None,
                 fname="ejemplo_pronostico_24h.pdf"):
    """Observado vs pronósticos de 24 h emitidos a las 00:00 de cada día (marcadores cada 3 h)."""
    idx = test.loc[start:start + pd.Timedelta(days=days) - pd.Timedelta(hours=1)].index
    fig, ax = plt.subplots(figsize=(7, 2.6))
    if lstm_band is not None:
        lo, hi = (_unstack(b).reindex(idx).values for b in lstm_band)
        ax.fill_between(idx, lo, hi, label="LSTM (rango semillas)", zorder=0, **BAND)
    ax.plot(idx, test.loc[idx].values, color="black", lw=2.0, label="Observado", zorder=3)
    for m, F in preds.items():
        line(ax, idx, _unstack(F).reindex(idx).values, m, zorder=2)
    for o in idx[idx.hour == 0]:
        ax.axvline(o, color="0.7", lw=0.7, ls=":", zorder=0)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))
    ax.set_ylabel(f"{name}: potencia", fontsize=8)
    ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.22),
              handlelength=3)
    _style(ax)
    fig.tight_layout()
    _save(fig, fname)


def plot_training(hists, fname="curva_entrenamiento.pdf"):
    """hists: {tso: historial de la semilla 0}. MSE en escala estandarizada."""
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.0))
    for ax, (tso, h) in zip(axes.ravel(), hists.items()):
        ep = np.arange(1, len(h["train"]) + 1)
        me = max(1, len(ep) // 10)
        ax.plot(ep, h["train"], color="black", ls="-", marker="o", mfc="white", ms=3,
                markevery=me, lw=1.1, label="Entrenamiento")
        ax.plot(ep, h["val"], color="0.45", ls="--", marker="s", ms=3, markevery=me, lw=1.1,
                label="Validación")
        ax.axvline(h["best_epoch"] + 1, color="0.3", ls=":", lw=0.9, label="Mejor época")
        ax.set_title(tso, fontsize=8)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Época", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("MSE (estandarizado)", fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=6.5, handlelength=3)
    fig.tight_layout()
    _save(fig, fname)


def plot_residuals(res, fname="residuos.pdf"):
    fig = res.plot_diagnostics(figsize=(7, 5), lags=48)
    for ax in fig.axes:
        ax.tick_params(labelsize=7); ax.title.set_fontsize(8)
    fig.tight_layout()
    _save(fig, fname)


# ---------------------------------------------------------------- LaTeX ---
def fit_column(tex):
    """Escala el tabular al ancho disponible si hace falta (columna o página completa)."""
    if "adjustbox" in tex:
        return tex
    width = "\\textwidth" if "\\begin{table*}" in tex else "\\columnwidth"
    tex = tex.replace("\\begin{tabular}", f"\\begin{{adjustbox}}{{max width={width}}}\n\\begin{{tabular}}")
    return tex.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")


def write_tex(fname, tex):
    (C.TAB_DIR / fname).write_text(fit_column(tex), encoding="utf-8")


def pval(p):
    return "$<$0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def num(x, k=2):
    return f"{x:.{k}f}".replace(".", ",").replace("-", "$-$") if x < 0 else f"{x:.{k}f}".replace(".", ",")


def fmt_minutes(seconds):
    m = seconds / 60
    return (f"{m:.1f}".replace(".", ",") + " min") if m >= 1 else f"{seconds:.0f} s"
