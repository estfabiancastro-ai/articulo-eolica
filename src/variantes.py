"""Estudio de variantes de la LSTM (L = C.LSTM_LOOKBACK, todas las semillas):
base, +objetivo residual, +hora del día, +ambas. La variante final se elige por el MSE de
VALIDACIÓN (relativo a la base, promediado sobre los TSO); la prueba solo se informa.

Uso:  python -m src.variantes
"""
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import evaluate as E
from . import models as M

VARIANTS = {"Base": (False, False, False), "Residual": (True, False, False),
            "Hora": (False, True, False), "Residual + hora": (True, True, False),
            "Hora + 4 regiones": (False, True, True)}


def main(only=None):
    """only: lista de variantes a entrenar; las demás se leen del CSV previo (si existe)."""
    rows = []
    allS = {n: D.load_series(st)[0] for st, n in C.TSOS.items()}
    for stem, name in C.TSOS.items():
        y = allS[name]
        others = pd.DataFrame({n: v for n, v in allS.items() if n != name})
        train, test = D.train_test_split(y)
        Y = M.target_matrix(pd.concat([train, test]), test)
        cap = train.max()
        for v, (res, cal, multi) in VARIANTS.items():
            if only and v not in only:
                continue
            for s in C.LSTM_SEEDS:
                F, h = M.train_lstm(train, test, C.LSTM_LOOKBACK, s, residual=res, calendar=cal,
                                    exog=others if multi else None)
                hm = E.horizon_metrics(Y, F.clip(lower=0), cap)
                rows.append({"TSO": name, "Variante": v, "seed": s, "val": h["best_val"],
                             "epoch": h["best_epoch"] + 1, "h1": hm.loc[1, "nRMSE"],
                             "h24": hm.loc[24, "nRMSE"], "avg": hm.loc["1-24", "nRMSE"]})
            r = pd.DataFrame(rows).query("TSO == @name and Variante == @v")
            print(f"[{name}] {v:16s} val {r.val.mean():.4f}±{r.val.std():.4f} | "
                  f"prueba 1-24 {r.avg.mean():.2f}±{r.avg.std():.2f} | épocas {r.epoch.mean():.0f}",
                  flush=True)
    df = pd.DataFrame(rows)
    prev = C.RESULTS_DIR / "variantes_lstm.csv"
    if only and prev.exists():
        old = pd.read_csv(prev)
        df = pd.concat([old[~old.Variante.isin(df.Variante.unique())], df], ignore_index=True)
        ti = {n: i for i, n in enumerate(C.TSOS.values())}
        vi = {v: i for i, v in enumerate(VARIANTS)}
        df = df.assign(_t=df.TSO.map(ti), _v=df.Variante.map(vi)).sort_values(
            ["_t", "_v", "seed"]).drop(columns=["_t", "_v"]).reset_index(drop=True)
    df.to_csv(C.RESULTS_DIR / "variantes_lstm.csv", index=False)

    g = df.groupby(["TSO", "Variante"], sort=False).agg(
        val=("val", "mean"), val_sd=("val", "std"), h1=("h1", "mean"), h24=("h24", "mean"),
        avg=("avg", "mean"), avg_sd=("avg", "std")).reset_index()
    base_val = g[g.Variante == "Base"].set_index("TSO")["val"]
    g["val_rel"] = g["val"] / g["TSO"].map(base_val)
    score = g.groupby("Variante", sort=False)["val_rel"].mean()
    best = score.idxmin()
    print("\nMSE de validación relativo a la base (promedio TSO):")
    print(score.round(4).to_string())
    print(f"\n==> Variante elegida por validación: {best}")

    # Tabla LaTeX
    lines = []
    for tso, gg in g.groupby("TSO", sort=False):
        bv = gg["val"].min()
        for j, (_, r) in enumerate(gg.iterrows()):
            val = f"{E.num(r.val, 3)}\\,$\\pm$\\,{E.num(r.val_sd, 3)}"
            val = f"\\textbf{{{val}}}" if np.isclose(r.val, bv) else val
            lines.append((f"\\multirow{{{len(gg)}}}{{*}}{{{tso}}}" if j == 0 else "") +
                         f" & {r.Variante} & {val} & {E.num(r.h1)} & {E.num(r.h24)} & "
                         f"{E.num(r.avg)}\\,$\\pm$\\,{E.num(r.avg_sd)} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    E.write_tex("variantes_lstm.tex", "\\begin{table}[!t]\n\\centering\n"
                "\\caption{Variantes de la LSTM ($L=" + str(C.LSTM_LOOKBACK) + "$\\,h): MSE de "
                "validación (escala estandarizada) y nRMSE de prueba (\\%), media de "
                f"{len(C.LSTM_SEEDS)} semillas. La variante se elige solo por validación "
                "(en negrita, el menor MSE de validación).}\n\\label{tab:variantes}\n"
                "\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{llcrrr}\n\\toprule\n"
                "TSO & Variante & MSE val. & $h{=}1$ & $h{=}24$ & 1--24\\,h \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\end{tabular}\n\\end{table}\n")
    return best


if __name__ == "__main__":
    import sys
    main(only=sys.argv[1:] or None)
