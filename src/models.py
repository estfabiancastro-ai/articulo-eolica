"""Modelos: LSTM (principal) y líneas base (persistencia, persistencia estacional, ARIMA, SARIMA).

Esquema común de evaluación (origen móvil diario, sin fuga de información):
en cada origen o = 00:00 de cada día de prueba se pronostican las 24 h siguientes
(h = 1..24) usando solo observaciones hasta o - 1 h. Los parámetros de todos los
modelos se estiman con datos anteriores a la prueba; en prueba solo se actualiza el
estado (ARIMA/SARIMA: append(refit=False)) o la ventana de entrada (LSTM).
Cada pronóstico es un DataFrame: filas = origen, columnas = h.
"""
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

from . import config as C

H = C.HORIZON


def origins(test):
    return test.index[test.index.hour == 0]


def _frame(rows, test):
    return pd.DataFrame(np.asarray(rows), index=origins(test), columns=range(1, H + 1))


def target_matrix(y_full, test):
    pos = y_full.index.get_indexer(origins(test))
    return _frame([y_full.values[i:i + H] for i in pos], test)


# ---------------------------------------------------------- referencias ---
def persistence(y_full, test):
    """y_hat(o+h-1) = y(o-1) para todo h."""
    pos = y_full.index.get_indexer(origins(test))
    return _frame([np.repeat(y_full.values[i - 1], H) for i in pos], test)


def seasonal_naive(y_full, test, m=None):
    """y_hat(o+h-1) = y(o+h-1-24): el mismo perfil del día anterior."""
    m = m or C.SEASONAL_PERIOD
    pos = y_full.index.get_indexer(origins(test))
    return _frame([y_full.values[i - m:i - m + H] for i in pos], test)


# ---------------------------------------------------------- ARIMA/SARIMA ---
def _fit(y, order, seasonal_order=(0, 0, 0, 0)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, order=order, seasonal_order=seasonal_order).fit(disp=False, maxiter=200)


def _try_fit(y, order, so):
    try:
        r = _fit(y, order, so)
        return {"order": order, "seasonal_order": so, "AIC": r.aic, "BIC": r.bic,
                "converged": bool(r.mle_retvals.get("converged", True))}
    except Exception:
        return None


def grid_search(train, d, D=0, seasonal=False, m=None, n_jobs=None):
    """Rejilla por AIC. seasonal=False -> ARIMA(p,d,q); True -> SARIMA con (P,Q) != (0,0).
    Devuelve (mejor_orden, mejor_orden_estacional, tabla)."""
    m = m or C.SEASONAL_PERIOD
    seas = [(0, 0, 0, 0)]
    if seasonal:
        seas = [(P, D, Q, m) for P in C.SEASONAL_PQ for Q in C.SEASONAL_PQ if (P, Q) != (0, 0) or D]
    jobs = [((p, d, q), so) for p, q in itertools.product(C.P_RANGE, C.Q_RANGE) for so in seas]
    rows = Parallel(n_jobs=n_jobs or C.N_JOBS)(delayed(_try_fit)(train, o, so) for o, so in jobs)
    tab = pd.DataFrame([r for r in rows if r]).sort_values("AIC").reset_index(drop=True)
    ok = tab[tab["converged"]]
    best = (ok if len(ok) else tab).iloc[0]
    return best["order"], best["seasonal_order"], tab


def sarima_forecasts(train, test, order, seasonal_order=(0, 0, 0, 0)):
    """Ajusta con el periodo previo a la prueba; en cada origen pronostica 24 h (dinámico)."""
    t0 = time.perf_counter()
    res = _fit(train, order, seasonal_order)
    fit_seconds = time.perf_counter() - t0
    full = res.append(test, refit=False)
    n_tr = len(train)
    rows = []
    for o in origins(test):
        i = n_tr + test.index.get_loc(o)
        rows.append(full.get_prediction(start=i, end=i + H - 1, dynamic=True).predicted_mean.values)
    return _frame(rows, test), res, fit_seconds


# ------------------------------------------------------------------ LSTM ---
def lstm_split(train):
    """Partición cronológica del periodo previo a la prueba: ajuste / validación (últimos 10 %)."""
    n_val = int(round(C.VAL_FRAC * len(train)))
    return train.iloc[:-n_val], train.iloc[-n_val:]


def train_lstm(train, test, lookback, seed, residual=None, calendar=None, exog=None):
    """Entrena una LSTM (2 capas, salida directa de 24 h) y pronostica en los orígenes de prueba.

    - Escalado (media/desv.) ajustado SOLO con la parte de ajuste.
    - Ventanas de entrenamiento: objetivos íntegramente dentro de la parte de ajuste.
    - Ventanas de validación: objetivos dentro de la validación (la entrada puede venir del ajuste).
    - Parada temprana con el MSE de validación; se restauran los mejores pesos.
    - residual=True: la red pronostica y(o+h-1) - y(o-1) (cambio respecto al último valor);
      el error es idéntico al del valor absoluto, así que el MSE de validación es comparable.
    - calendar=True: cada paso de la ventana incluye sen/cos de la hora del día.
    - exog: DataFrame con otras series (p. ej. las demás regiones) alineado al índice completo;
      cada columna se estandariza con la parte de ajuste y entra solo con valores pasados.
    Devuelve (pronóstico DataFrame, historial {'train': [...], 'val': [...], 'best_epoch'}).
    """
    residual = C.LSTM_RESIDUAL if residual is None else residual
    calendar = C.LSTM_CALENDAR if calendar is None else calendar
    import torch
    import torch.nn as nn

    fit, val = lstm_split(train)
    L = lookback
    mu, sd = fit.mean(), fit.std()
    y_full = pd.concat([train, test])
    z = ((y_full - mu) / sd).values.astype(np.float32)
    hr = 2 * np.pi * y_full.index.hour.values / 24
    cols = [z] + ([np.sin(hr), np.cos(hr)] if calendar else [])
    if exog is not None:
        ex = exog.reindex(y_full.index)
        ex_fit = ex.loc[fit.index]
        cols += [((ex[c] - ex_fit[c].mean()) / ex_fit[c].std()).values for c in ex.columns]
    feats = np.column_stack(cols).astype(np.float32)
    n_fit, n_tr = len(fit), len(train)

    def windows(idx):  # idx = posición del primer valor a pronosticar
        X = np.stack([feats[i - L:i] for i in idx])
        Y = np.stack([z[i:i + H] - (z[i - 1] if residual else 0) for i in idx])
        return torch.tensor(X), torch.tensor(Y)

    Xt, Yt = windows(np.arange(L, n_fit - H + 1))
    Xv, Yv = windows(np.arange(n_fit, n_tr - H + 1))
    pos = y_full.index.get_indexer(origins(test))
    Xte = torch.tensor(np.stack([feats[i - L:i] for i in pos]))
    last = z[pos - 1][:, None] if residual else 0.0

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed); np.random.seed(seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(feats.shape[1], C.LSTM_HIDDEN, num_layers=C.LSTM_LAYERS,
                                dropout=C.LSTM_DROPOUT, batch_first=True)
            self.drop = nn.Dropout(C.LSTM_DROPOUT)
            self.head = nn.Linear(C.LSTM_HIDDEN, H)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1]))

    t_start = time.perf_counter()
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=C.LSTM_LR)
    loss_fn = nn.MSELoss()
    xt, yt, xv, yv = Xt.to(dev), Yt.to(dev), Xv.to(dev), Yv.to(dev)
    g = torch.Generator(device="cpu").manual_seed(seed)
    hist = {"train": [], "val": []}
    best, state, wait, best_ep = np.inf, None, 0, 0
    for ep in range(C.LSTM_EPOCHS):
        net.train()
        tot = 0.0
        for b in torch.randperm(len(xt), generator=g).split(C.LSTM_BATCH):
            b = b.to(dev)
            opt.zero_grad()
            loss = loss_fn(net(xt[b]), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(xv), yv).item()
        hist["train"].append(tot / len(xt)); hist["val"].append(v)
        if v < best - 1e-5:
            best, best_ep, wait = v, ep, 0
            state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= C.LSTM_PATIENCE:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        P = (net(Xte.to(dev)).cpu().numpy() + last) * sd + mu
    if dev == "cuda":
        torch.cuda.synchronize()
    hist["best_epoch"], hist["best_val"] = best_ep, best
    hist["seconds"] = time.perf_counter() - t_start
    return _frame(P, test), hist
