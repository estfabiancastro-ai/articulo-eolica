"""Reproduce la Tabla II, la Tabla III y la Fig. 2 del artículo corto (paper/wwwe2027)
a partir de los pronósticos guardados en results/, sin reentrenar ningún modelo.

Uso (desde la raíz del proyecto):  python -m src.wwwe2027
Escribe results/wwwe2027_tabla2.csv, results/wwwe2027_tabla3.csv y
rmse_vs_horizonte.pdf en paper/figures/ y paper/wwwe2027/figures/.
"""
import json
import shutil

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as E

BASES = ("Persistencia", "Pers. estacional", "ARIMA", "SARIMA")
PAIRS = (("LSTM", "Persistencia"), ("LSTM", "ARIMA"), ("SARIMA", "Persistencia"))


def main():
    caps = {k: v["cap"] for k, v in
            json.loads((C.RESULTS_DIR / "resumen.json").read_text(encoding="utf-8")).items()}
    tab2, tab3, curves, sds = [], [], {}, {}
    for stem, tso in C.TSOS.items():
        raw = pd.read_csv(C.RESULTS_DIR / f"pron_24h_{stem}.csv", header=[0, 1], index_col=0)
        Y = raw["Observado"]
        F = {m: [raw[m]] for m in BASES}
        F["LSTM"] = [raw[f"LSTM_s{s}"] for s in C.LSTM_SEEDS]
        nr = {m: np.stack([E.horizon_metrics(Y, f, caps[tso])["nRMSE"].values for f in fs])
              for m, fs in F.items()}                       # semillas x (24 h + bloques + 1-24)
        pers = nr["Persistencia"][0]
        curves[tso] = pd.DataFrame({m: v.mean(axis=0)[:24] for m, v in nr.items()}, index=range(1, 25))
        sds[tso] = nr["LSTM"][:, :24].std(axis=0, ddof=1)
        for m, v in nr.items():
            tab2.append({"TSO": tso, "Modelo": m, "h=1": v[:, 0].mean(), "h=24": v[:, 23].mean(),
                         "1-24": v[:, -1].mean(),
                         "1-24_sd": v[:, -1].std(ddof=1) if len(v) > 1 else np.nan,
                         "SS": 100 * (1 - v[:, -1] / pers[-1]).mean()})
        for a, b in PAIRS:
            for h, (dm, p) in E.dm_by_horizon(Y, F[a], F[b][0], (1, 24)).items():
                tab3.append({"Modelo": a, "Base": b, "TSO": tso, "h": h, "DM": dm, "p": p})
    tab2 = pd.DataFrame(tab2)
    mean = (tab2.groupby("Modelo", sort=False)[["h=1", "h=24", "1-24", "SS"]].mean().reset_index()
            .assign(TSO="Media (4 TSO)"))
    tab2 = pd.concat([tab2, mean], ignore_index=True)
    tab3 = pd.DataFrame(tab3)
    tab2.to_csv(C.RESULTS_DIR / "wwwe2027_tabla2.csv", index=False)
    tab3.to_csv(C.RESULTS_DIR / "wwwe2027_tabla3.csv", index=False)
    E.plot_rmse_horizon(curves, sds)
    dst = C.ROOT / "paper" / "wwwe2027" / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(C.FIG_DIR / "rmse_vs_horizonte.pdf", dst)
    print(tab2.round(2).to_string(index=False))
    print(tab3.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
