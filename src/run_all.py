"""Experimento completo: LSTM (principal) vs líneas base, pronóstico horario de 24 h con origen móvil.

Uso (desde la raíz del proyecto):
    python -m src.run_all            # todo (reutiliza la búsqueda AIC si está en results/)
    python -m src.run_all --reuse    # reutiliza también las LSTM ya entrenadas (results/lstm_*.pkl)
    python -m src.run_all --refit-arima   # fuerza a repetir la búsqueda AIC
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd

from . import analysis as A
from . import config as C
from . import data as D
from . import evaluate as E
from . import models as M

BASES = ("Persistencia", "Pers. estacional", "ARIMA", "SARIMA")
HS = [str(h) for h in C.REPORT_H] + ["1-6", "7-24", "1-24"]
ENS = "LSTM ens."
DMH = [str(h) for h in C.REPORT_H] + ["1-24"]   # horizontes de la prueba DM


# ------------------------------------------------------------ por TSO ---
def run_tso(stem, name, y, args):
    t0 = time.time()
    train, test = D.train_test_split(y)
    cap = train.max()                      # capacidad aproximada (máximo antes de la prueba)
    y_full = pd.concat([train, test])
    Y = M.target_matrix(y_full, test)
    info = {"cap": float(cap)}

    # Identificación y búsqueda AIC (con caché) -----------------------------------
    st = A.stationarity(train)
    fs = A.seasonal_strength(train)
    d, Dd = st["d"], int(fs > C.SEASONAL_STRENGTH_D)
    info.update(st=st, Fs=fs, d=d, D=Dd)
    cache = C.RESULTS_DIR / f"aic_{stem}.json"
    if cache.exists() and not args.refit_arima:
        c = json.loads(cache.read_text())
        order, s_order, s_seas = tuple(c["arima"]), tuple(c["sarima"]), tuple(c["seasonal"])
        aic_a, aic_s = c["tab_a"][0]["AIC"], c["tab_s"][0]["AIC"]
        n_fits = len(c["tab_a"]) + len(c["tab_s"])
        info["t_grid"] = c.get("t_grid")
    else:
        tg = time.perf_counter()
        order, _, tab_a = M.grid_search(train, d)
        s_order, s_seas, tab_s = M.grid_search(train, d, D=Dd, seasonal=True)
        info["t_grid"] = time.perf_counter() - tg
        cache.write_text(json.dumps({
            "arima": order, "sarima": s_order, "seasonal": s_seas, "t_grid": info["t_grid"],
            "tab_a": tab_a.astype({"order": str, "seasonal_order": str}).to_dict("records"),
            "tab_s": tab_s.astype({"order": str, "seasonal_order": str}).to_dict("records"),
        }, default=str))
        aic_a, aic_s, n_fits = tab_a["AIC"].min(), tab_s["AIC"].min(), len(tab_a) + len(tab_s)
    info.update(arima=order, sarima=s_order, seasonal=s_seas, aic_arima=float(aic_a),
                aic_sarima=float(aic_s), n_fits=n_fits)
    print(f"[{name}] d={d} F_s={fs:.3f} D={Dd} | ARIMA{order} SARIMA{s_order}{s_seas}", flush=True)

    # Líneas base -------------------------------------------------------------------
    F = {"Persistencia": M.persistence(y_full, test),
         "Pers. estacional": M.seasonal_naive(y_full, test)}
    F["ARIMA"], res_a, ta = M.sarima_forecasts(train, test, order)
    F["SARIMA"], res_s, ts_ = M.sarima_forecasts(train, test, s_order, s_seas)
    info["t_fit_arima"], info["t_fit_sarima"] = ta, ts_
    info["n_obs_arima"] = int(res_a.nobs)
    burn = 2 * C.SEASONAL_PERIOD + 10
    info["lb_arima"] = E.ljung_box_p(res_a.resid.iloc[burn:])
    info["lb_sarima"] = E.ljung_box_p(res_s.resid.iloc[burn:])
    print(f"[{name}] líneas base listas ({time.time() - t0:.0f} s)", flush=True)

    # LSTM: ablación de ventana x semillas (con caché) ---------------------------
    lcache = C.RESULTS_DIR / f"lstm_{stem}.pkl"
    if args.reuse and lcache.exists():
        lstm = pickle.loads(lcache.read_bytes())
    else:
        lstm = {}
        for L in C.LSTM_ABLATION:
            for s in C.LSTM_SEEDS:
                ts = time.time()
                lstm[(L, s)] = M.train_lstm(train, test, L, s)
                h = lstm[(L, s)][1]
                print(f"[{name}] LSTM L={L} semilla={s}: mejor época {h['best_epoch'] + 1}, "
                      f"val MSE {h['best_val']:.4f} ({time.time() - ts:.0f} s)", flush=True)
        lcache.write_bytes(pickle.dumps(lstm))
    info["t_lstm_main"] = sum(lstm[(C.LSTM_LOOKBACK, s)][1].get("seconds", np.nan) for s in C.LSTM_SEEDS)
    info["t_lstm_all"] = sum(v[1].get("seconds", np.nan) for v in lstm.values())
    lstm_main = [lstm[(C.LSTM_LOOKBACK, s)][0] for s in C.LSTM_SEEDS]
    lstm_main = [f.clip(lower=0) for f in lstm_main]
    ens = sum(lstm_main) / len(lstm_main)
    F = {k: v.clip(lower=0) for k, v in F.items()}   # potencia >= 0, igual para todos

    # Métricas -----------------------------------------------------------------------
    hm = {m: E.horizon_metrics(Y, f, cap) for m, f in F.items()}
    hm_seeds = [E.horizon_metrics(Y, f, cap) for f in lstm_main]
    rmse_p = hm["Persistencia"]["RMSE"]
    rows = []
    for m in BASES:
        for h in hm[m].index:
            r = hm[m].loc[h]
            rows.append({"TSO": name, "Modelo": m, "h": str(h), "MAE": r.MAE, "RMSE": r.RMSE,
                         "nRMSE": r.nRMSE, "SS": 100 * (1 - r.RMSE / rmse_p.loc[h]),
                         "MAE_sd": 0.0, "RMSE_sd": 0.0, "nRMSE_sd": 0.0, "SS_sd": 0.0})
    stack = {k: np.stack([s[k].values for s in hm_seeds]) for k in ("MAE", "RMSE", "nRMSE")}
    stack["SS"] = 100 * (1 - stack["RMSE"] / rmse_p.values)
    for j, h in enumerate(hm_seeds[0].index):
        rows.append({"TSO": name, "Modelo": "LSTM", "h": str(h),
                     **{k: v[:, j].mean() for k, v in stack.items()},
                     **{f"{k}_sd": v[:, j].std(ddof=1) for k, v in stack.items()}})
    hm_e = E.horizon_metrics(Y, ens, cap)
    for h in hm_e.index:
        r = hm_e.loc[h]
        rows.append({"TSO": name, "Modelo": ENS, "h": str(h), "MAE": r.MAE, "RMSE": r.RMSE,
                     "nRMSE": r.nRMSE, "SS": 100 * (1 - r.RMSE / rmse_p.loc[h]),
                     "MAE_sd": 0.0, "RMSE_sd": 0.0, "nRMSE_sd": 0.0, "SS_sd": 0.0})
    met = pd.DataFrame(rows)

    # IC del SS 1-24 h por bootstrap de bloques de días --------------------------------
    boot = []
    for m, fl in [("Pers. estacional", [F["Pers. estacional"]]), ("ARIMA", [F["ARIMA"]]),
                  ("SARIMA", [F["SARIMA"]]), ("LSTM", lstm_main), (ENS, [ens])]:
        ss0, lo, hi = E.bootstrap_ss(Y, fl, F["Persistencia"])
        boot.append({"TSO": name, "Modelo": m, "SS": ss0, "lo": lo, "hi": hi})
    info["boot"] = boot

    # Diebold-Mariano por horizonte -------------------------------------------------
    dm = {}
    for base in ("ARIMA", "Persistencia", "SARIMA"):
        for h, (st_, p) in E.dm_by_horizon(Y, lstm_main, F[base], C.REPORT_H).items():
            dm[(base, str(h))] = (st_, p)
    info["ensemble_nRMSE_1_24"] = float(E.horizon_metrics(Y, ens, cap).loc["1-24", "nRMSE"])

    # Ablación: val MSE (escala estandarizada) y nRMSE de prueba 1-24 h ------------------
    abl = []
    for L in C.LSTM_ABLATION:
        vals = [lstm[(L, s)][1]["best_val"] for s in C.LSTM_SEEDS]
        tst = [E.horizon_metrics(Y, lstm[(L, s)][0].clip(lower=0), cap).loc["1-24", "nRMSE"]
               for s in C.LSTM_SEEDS]
        eps = [lstm[(L, s)][1]["best_epoch"] + 1 for s in C.LSTM_SEEDS]
        abl.append({"TSO": name, "L": L, "val": np.mean(vals), "val_sd": np.std(vals, ddof=1),
                    "test": np.mean(tst), "test_sd": np.std(tst, ddof=1), "epoch": np.mean(eps)})

    curve = pd.DataFrame({m: hm[m]["nRMSE"].iloc[:24] for m in BASES})
    curve["LSTM"] = stack["nRMSE"][:, :24].mean(axis=0)
    curve.index = curve.index.astype(int)
    curve_sd = pd.Series(stack["nRMSE"][:, :24].std(axis=0, ddof=1), index=curve.index)

    pd.concat({**F, **{f"LSTM_s{s}": f for s, f in zip(C.LSTM_SEEDS, lstm_main)},
               "Observado": Y}, axis=1).to_csv(C.RESULTS_DIR / f"pron_24h_{stem}.csv")
    print(f"[{name}] listo en {time.time() - t0:.0f} s", flush=True)
    detail = {"test": test, "F": F, "lstm": lstm_main, "res_s": res_s,
              "hist": lstm[(C.LSTM_LOOKBACK, C.LSTM_SEEDS[0])][1]}
    return met, dm, pd.DataFrame(abl), curve, curve_sd, info, detail


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reutiliza LSTM entrenadas")
    ap.add_argument("--refit-arima", action="store_true", help="repite la búsqueda AIC")
    args = ap.parse_args()
    for d in (C.FIG_DIR, C.TAB_DIR, C.RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    series, n_out = {}, {}
    for stem, name in C.TSOS.items():
        series[name], n_out[name], _ = D.load_series(stem)
    train0, test0 = D.train_test_split(next(iter(series.values())))
    fit0, val0 = M.lstm_split(train0)
    print(f"Serie horaria: {len(train0) + len(test0)} h | ajuste {len(fit0)} | validación "
          f"{len(val0)} | prueba {len(test0)} ({C.TEST_DAYS} orígenes)", flush=True)

    A.plot_series(series, test0.index[0])
    A.plot_profiles(series)
    trains = {k: D.train_test_split(v)[0] for k, v in series.items()}
    desc = A.descriptive(trains, n_out)

    mets, dms, abls, curves, sds, infos, det = [], {}, [], {}, {}, {}, {}
    for stem, name in C.TSOS.items():
        met, dm, abl, curve, sd, info, detail = run_tso(stem, name, series[name], args)
        mets.append(met); dms[name] = dm; abls.append(abl)
        curves[name], sds[name], infos[name], det[name] = curve, sd, info, detail
    met, abl = pd.concat(mets, ignore_index=True), pd.concat(abls, ignore_index=True)
    met.to_csv(C.RESULTS_DIR / "metricas_horario.csv", index=False)
    abl.to_csv(C.RESULTS_DIR / "ablacion_ventana.csv", index=False)
    pd.DataFrame([{"TSO": t, "Base": b, "h": h, "DM": v[0], "p": v[1]}
                  for t, dm in dms.items() for (b, h), v in dm.items()]).to_csv(
        C.RESULTS_DIR / "diebold_mariano.csv", index=False)

    # Figuras ---------------------------------------------------------------------
    A.plot_acf_pacf(trains, {k: infos[k]["d"] for k in series})
    E.plot_rmse_horizon(curves, sds)
    E.plot_training({k: det[k]["hist"] for k in det})
    dd = det[C.MAIN_TSO]
    test = dd["test"]
    # 3 días consecutivos de prueba con mayor variabilidad (rampas), para ilustrar
    start = test.rolling(72).std().shift(-71).iloc[::24].idxmax()
    lo = pd.concat(dd["lstm"]).groupby(level=0).min()
    hi = pd.concat(dd["lstm"]).groupby(level=0).max()
    E.plot_example(test, {"LSTM": sum(dd["lstm"]) / len(dd["lstm"]), "ARIMA": dd["F"]["ARIMA"]},
                   C.MAIN_TSO, start, days=3, lstm_band=(lo, hi))
    E.plot_residuals(dd["res_s"])

    boot = pd.DataFrame([b for i in infos.values() for b in i["boot"]])
    boot.to_csv(C.RESULTS_DIR / "bootstrap_ss.csv", index=False)
    write_tables(desc, infos, met, dms, abl)
    write_boot_table(boot)
    write_macros(train0, test0, fit0, val0, n_out, infos, met, abl, start)
    (C.RESULTS_DIR / "resumen.json").write_text(json.dumps(infos, indent=2, default=str),
                                                encoding="utf-8")
    summary(met, dms, abl, infos)


def summary(met, dms, abl, infos):
    pd.set_option("display.width", 200)
    t = met.pivot_table(index=["TSO", "Modelo"], columns="h", values="nRMSE", sort=False)[HS]
    print("\n== nRMSE (%) por horizonte (LSTM: media de las semillas) ==")
    print(t.round(2).to_string())
    print("\n== SS 1-24 h (%) vs persistencia ==")
    print(met[met.h == "1-24"].pivot_table(index="TSO", columns="Modelo", values="SS",
                                            sort=False).round(1).to_string())
    print("\n== DM (LSTM vs base): estadístico [p] ==")
    for tso, dm in dms.items():
        for b in ("ARIMA", "Persistencia"):
            print(f"{tso:11s} vs {b:12s} " + "  ".join(
                f"h={h}: {dm[(b, h)][0]:+.2f} [{dm[(b, h)][1]:.3f}]" for h in DMH))
    print("\n== Ablación de ventana ==")
    print(abl.round(4).to_string(index=False))
    print("\nEnsamble (promedio de semillas) nRMSE 1-24:",
          {k: round(v["ensemble_nRMSE_1_24"], 2) for k, v in infos.items()})
    print("\n== IC 95 % del SS 1-24 h (bootstrap por bloques de días) ==")
    print(pd.DataFrame([b for i in infos.values() for b in i["boot"]]).round(1).to_string(index=False))
    print("\n== Tiempos ==")
    for k, i in infos.items():
        print(f"{k:11s} rejilla {i.get('t_grid')} s | ajuste ARIMA {i['t_fit_arima']:.1f} s, "
              f"SARIMA {i['t_fit_sarima']:.1f} s (n={i['n_obs_arima']}) | LSTM 5 semillas "
              f"{i['t_lstm_main']:.1f} s | LSTM 60 entr. {i['t_lstm_all']:.1f} s")


# --------------------------------------------------------------- tablas ---
def _order(o):
    return "(" + ",".join(str(int(v)) for v in o) + ")"


def _pm(m, s, k=2):
    return f"{E.num(m, k)}\\,$\\pm$\\,{E.num(s, k)}"


def _stars(dm, p):
    s = "**" if p < 0.01 else ("*" if p < 0.05 else "")
    return f"{E.num(dm)}{'$^{' + s + '}$' if s else ''}"


def write_tables(desc, infos, met, dms, abl):
    n, p = E.num, E.pval
    # Descriptivos ---------------------------------------------------------------
    lines = [f"{k} & {n(r['Media'],1)} & {n(r['Desv. est.'],1)} & {n(r['Mín.'],1)} & "
             f"{n(r['Mediana'],1)} & {n(r['Máx.'],1)} & {n(r['CV'],2)} & {int(r['Atípicos corregidos'])} \\\\"
             for k, r in desc.iterrows()]
    E.write_tex("descriptivos.tex", "\\begin{table}[!t]\n\\centering\n"
                "\\caption{Estadísticos de la potencia media horaria antes del periodo de prueba "
                "y número de valores de 15\\,min corregidos por el filtro de Hampel.}\n\\label{tab:desc}\n"
                "\\small\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrrrrrr}\n\\toprule\n"
                "TSO & Media & D.E. & Mín. & Med. & Máx. & CV & Atíp. \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # Estacionariedad ---------------------------------------------------------------
    lines = []
    for k, i in infos.items():
        s = i["st"]
        lines.append(f"{k} & {n(s['ADF nivel'])} ({p(s['pADF nivel'])}) & "
                     f"{n(s['KPSS nivel'],3)} ({p(s['pKPSS nivel'])}) & "
                     f"{n(s['KPSS dif'],3)} ({p(s['pKPSS dif'])}) & {n(i['Fs'],3)} & {i['d']} & {i['D']} \\\\")
    E.write_tex("estacionariedad.tex", "\\begin{table}[!t]\n\\centering\n"
                "\\caption{Pruebas de estacionariedad (estadístico y valor $p$), fuerza estacional "
                "diaria $F_s$ y órdenes de diferenciación elegidos. El valor $p$ de KPSS está acotado "
                "a $[0{,}01;\\,0{,}10]$ por las tablas de la prueba.}\n\\label{tab:estacionariedad}\n"
                "\\small\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lcccccc}\n\\toprule\n"
                "TSO & ADF nivel & KPSS nivel & KPSS $\\Delta y$ & $F_s$ & $d$ & $D$ \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # Modelos ARIMA seleccionados ---------------------------------------------------
    lines = [f"{k} & {_order(i['arima'])} & {n(i['aic_arima'],0)} & {p(i['lb_arima'])} & "
             f"{_order(i['sarima'])}{_order(i['seasonal'][:3])} & {n(i['aic_sarima'],0)} & "
             f"{p(i['lb_sarima'])} \\\\" for k, i in infos.items()]
    E.write_tex("seleccion_aic.tex", "\\begin{table}[!t]\n\\centering\n"
                "\\caption{Líneas base ARIMA/SARIMA seleccionadas por AIC y valor $p$ de la prueba "
                "de Ljung--Box (24 rezagos) sobre los residuos.}\n\\label{tab:aic}\n"
                "\\small\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lcrccrc}\n\\toprule\n"
                "& \\multicolumn{3}{c}{ARIMA$(p,d,q)$} & \\multicolumn{3}{c}{SARIMA$(p,d,q)(P,D,Q)_{24}$} \\\\\n"
                "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
                "TSO & Orden & AIC & LB $p$ & Orden & AIC & LB $p$ \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # Métricas por horizonte y por bloques ---------------------------------------------
    HH = [str(h) for h in C.REPORT_H]
    lines = []
    for tso, g in met.groupby("TSO", sort=False):
        piv = {c: g.pivot_table(index="Modelo", columns="h", values=c, sort=False)
               for c in ("MAE", "RMSE", "nRMSE", "SS", "nRMSE_sd", "SS_sd", "MAE_sd", "RMSE_sd")}
        models = list(dict.fromkeys(g["Modelo"]))
        best = {h: piv["nRMSE"][h].min() for h in HS}
        for j, m in enumerate(models):
            is_l = m == "LSTM"

            def cell(col, h, k=2):
                v = piv[col].loc[m, h]
                s = _pm(v, piv[col + "_sd"].loc[m, h], k) if is_l else n(v, k)
                return f"\\textbf{{{s}}}" if col == "nRMSE" and np.isclose(v, best[h]) else s
            pers = m == "Persistencia"
            lines.append((f"\\multirow{{{len(models)}}}{{*}}{{{tso}}}" if j == 0 else "") +
                         f" & {m} & " + " & ".join(cell("nRMSE", h) for h in HH + ["1-6", "7-24"]) +
                         f" & {cell('MAE', '1-24', 1)} & {cell('RMSE', '1-24', 1)} & "
                         f"{cell('nRMSE', '1-24')} & {'--' if pers else cell('SS', '1-24', 1)} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    k = len(HH)
    hcols = " & ".join(f"$h{{=}}{h}$" for h in HH)
    E.write_tex("metricas_horario.tex", "\\begin{table*}[!t]\n\\centering\n"
                "\\caption{Pronóstico horario de las próximas 24\\,h con origen móvil diario "
                f"({C.TEST_DAYS} orígenes de prueba). nRMSE en \\% de la capacidad aproximada "
                "(máximo previo a la prueba), por horizonte y por bloques de horizontes (1--6\\,h y "
                "7--24\\,h, errores agrupados); MAE y RMSE en las unidades del conjunto de datos; "
                "SS: mejora del RMSE frente a persistencia (\\%). LSTM: media\\,$\\pm$\\,desv. est. "
                f"de {len(C.LSTM_SEEDS)} semillas; LSTM ens.: promedio de los pronósticos de las "
                f"{len(C.LSTM_SEEDS)} semillas. En negrita, el menor nRMSE por TSO y "
                "columna.}\n\\label{tab:metricas}\n"
                "\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
                "\\begin{tabular}{ll" + "r" * (k + 2) + "rrrr}\n\\toprule\n"
                f"& & \\multicolumn{{{k}}}{{c}}{{nRMSE (\\%) por horizonte}} & "
                "\\multicolumn{2}{c}{nRMSE (\\%) por bloque} & "
                "\\multicolumn{4}{c}{Promedio 1--24\\,h} \\\\\n"
                f"\\cmidrule(lr){{3-{2 + k}}}\\cmidrule(lr){{{3 + k}-{4 + k}}}"
                f"\\cmidrule(lr){{{5 + k}-{8 + k}}}\n"
                f"TSO & Modelo & {hcols} & 1--6\\,h & 7--24\\,h & MAE & RMSE & nRMSE & SS \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\end{tabular}\n\\end{table*}\n")

    # Diebold-Mariano ---------------------------------------------------------------------
    lines = []
    for tso, dm in dms.items():
        cells = [_stars(*dm[(b, h)]) for b in ("ARIMA", "Persistencia") for h in DMH]
        lines.append(f"{tso} & " + " & ".join(cells) + " \\\\")
    hh = " & ".join(["1", "6", "12", "24", "1--24"] * 2)
    k = len(DMH)
    E.write_tex("dm_horario.tex", "\\begin{table*}[!t]\n\\centering\n"
                "\\caption{Estadístico de Diebold--Mariano (pérdida cuadrática, corrección de Harvey) "
                "de la LSTM frente a cada línea base, por horizonte. Valores negativos favorecen a la "
                "LSTM; la pérdida de la LSTM es la media de las semillas. $^{*}p<0{,}05$; "
                "$^{**}p<0{,}01$.}\n\\label{tab:dm}\n"
                "\\small\n\\begin{tabular}{l" + "r" * (2 * k) + "}\n\\toprule\n"
                f"& \\multicolumn{{{k}}}{{c}}{{LSTM vs ARIMA}} & \\multicolumn{{{k}}}{{c}}{{LSTM vs persistencia}} \\\\\n"
                f"\\cmidrule(lr){{2-{k + 1}}}\\cmidrule(lr){{{k + 2}-{2 * k + 1}}}\n"
                f"TSO \\textbackslash{{}} $h$ & {hh} \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    # Ablación ----------------------------------------------------------------------------
    lines = []
    for tso, g in abl.groupby("TSO", sort=False):
        bv = g["val"].min()
        cells = []
        for _, r in g.iterrows():
            v = _pm(r["val"], r["val_sd"], 3)
            cells += [f"\\textbf{{{v}}}" if np.isclose(r["val"], bv) else v, _pm(r["test"], r["test_sd"])]
        lines.append(f"{tso} & " + " & ".join(cells) + " \\\\")
    Ls = list(abl["L"].unique())
    E.write_tex("ablacion_ventana.tex", "\\begin{table}[!t]\n\\centering\n"
                "\\caption{Ablación de la ventana de entrada $L$ de la LSTM: MSE de validación "
                "(escala estandarizada) y nRMSE 1--24\\,h de prueba (\\%), media\\,$\\pm$\\,desv. est. "
                "de las semillas. En negrita, el menor MSE de validación.}\n\\label{tab:ablacion}\n"
                "\\scriptsize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{l" + "rr" * len(Ls) + "}\n\\toprule\n"
                "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$L={L}$\\,h}}" for L in Ls) + " \\\\\n"
                + "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(Ls))) + "\n"
                "TSO" + " & Val. & Prueba" * len(Ls) + " \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def write_boot_table(boot):
    models = list(dict.fromkeys(boot["Modelo"]))
    lines = []
    for tso, g in boot.groupby("TSO", sort=False):
        g = g.set_index("Modelo")
        lines.append(f"{tso} & " + " & ".join(
            f"{E.num(g.loc[m, 'SS'], 1)} [{E.num(g.loc[m, 'lo'], 1)}; {E.num(g.loc[m, 'hi'], 1)}]"
            for m in models) + " \\\\")
    E.write_tex("ic_ss.tex", "\\begin{table*}[!t]\n\\centering\n"
                "\\caption{Mejora del RMSE frente a persistencia (SS, \\%, promedio 1--24\\,h) con "
                f"intervalo de confianza del 95\\,\\% por bootstrap de bloques móviles de "
                f"{C.BOOT_BLOCK_DAYS} días ({C.BOOT_N} réplicas). Para la LSTM, SS medio de las "
                "semillas.}\n\\label{tab:ic}\n"
                "\\footnotesize\n\\begin{tabular}{l" + "c" * len(models) + "}\n\\toprule\n"
                "TSO & " + " & ".join(models) + " \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")


def write_macros(train, test, fit, val, n_out, infos, met, abl, start):
    avg = met[met.h == "1-24"].groupby("Modelo")[["nRMSE", "SS"]].mean()
    by_h = met.groupby(["Modelo", "h"])[["nRMSE", "SS"]].mean()
    mac = {
        "nTotal": len(train) + len(test), "nTrain": len(train), "nFit": len(fit), "nVal": len(val),
        "nTest": len(test), "nDaysTest": C.TEST_DAYS, "nSeeds": len(C.LSTM_SEEDS),
        "lookback": C.LSTM_LOOKBACK, "nFits": sum(i["n_fits"] for i in infos.values()),
        "nOutliers": sum(n_out.values()),
        "trainStart": train.index[0].strftime("%d/%m/%Y"), "fitEnd": fit.index[-1].strftime("%d/%m/%Y"),
        "valStart": val.index[0].strftime("%d/%m/%Y"), "testStart": test.index[0].strftime("%d/%m/%Y"),
        "testEnd": test.index[-1].strftime("%d/%m/%Y"), "exampleStart": start.strftime("%d/%m/%Y"),
        "meanBestEpoch": E.num(abl.loc[abl.L == C.LSTM_LOOKBACK, "epoch"].mean(), 0),
    }
    tags = {"Persistencia": "Pers", "Pers. estacional": "SNaive", "ARIMA": "Arima",
            "SARIMA": "Sarima", "LSTM": "Lstm", ENS: "LstmEns"}
    for m, tag in tags.items():
        mac[f"nrmse{tag}"] = E.num(avg.loc[m, "nRMSE"])
        if m != "Persistencia":
            mac[f"ss{tag}"] = E.num(avg.loc[m, "SS"], 1)
        for h, w in [("1-6", "Short"), ("7-24", "Long")]:
            mac[f"nrmse{tag}{w}"] = E.num(by_h.loc[(m, h), "nRMSE"])
            if m != "Persistencia":
                mac[f"ss{tag}{w}"] = E.num(by_h.loc[(m, h), "SS"], 1)
        for h, w in [("1", "One"), ("24", "TwentyFour")]:
            mac[f"nrmse{tag}H{w}"] = E.num(by_h.loc[(m, h), "nRMSE"])
            if m != "Persistencia":
                mac[f"ss{tag}H{w}"] = E.num(by_h.loc[(m, h), "SS"], 1)
    gain = 100 * (1 - avg.loc["LSTM", "nRMSE"] / avg.loc["ARIMA", "nRMSE"])
    mac["gainLstmArima"] = E.num(gain, 1)
    # tiempos de cómputo (reloj de pared)
    t_arima = sum(i["t_fit_arima"] + i["t_fit_sarima"] for i in infos.values())
    t_grid = [i.get("t_grid") for i in infos.values()]
    mac["timeArima"] = E.fmt_minutes(t_arima)
    if all(t is not None for t in t_grid):
        mac["timeArimaGrid"] = E.fmt_minutes(sum(t_grid))
    mac["timeLstm"] = E.fmt_minutes(sum(i["t_lstm_main"] for i in infos.values()))
    mac["timeLstmAll"] = E.fmt_minutes(sum(i["t_lstm_all"] for i in infos.values()))
    best = avg["nRMSE"].idxmin()
    mac["bestModel"], mac["bestRMSE"] = best, E.num(avg.loc[best, "nRMSE"])
    (C.TAB_DIR / "numeros.tex").write_text(
        "% Generado por src/run_all.py: no editar a mano (promedios sobre los 4 TSO)\n" +
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
