"""Сравнение методов временных рядов с квантильным бустингом на кросс-валидации со скользящим началом прогноза.

Ряд = сотрудник × операция, наблюдения — его рабочие дни по этой операции (по порядку). Каждый метод каждое утро
прогнозирует выработку на сегодня, зная факты по вчерашний день включительно (прогноз на один шаг вперёд), и даёт
интервал 80%. Параметры моделей оцениваются на обучающей части окна и внутри тестового окна не меняются — меняется
только состояние ряда (новые факты), как в работе: модель переобучают раз в несколько недель, а прогноз — каждый день.

Методы: наивный («как в прошлый раз»), сезонный наивный («как в этот день недели в прошлый раз»), скользящее среднее
за 7 наблюдений (наш бейзлайн), простое экспоненциальное сглаживание (ETS A,N,N), Холт с затуханием (ETS A,Ad,N),
ARIMA(p,d,q), SARIMAX — ARIMA с планом дня как внешним регрессором, LSTM (глобальная рекуррентная нейросеть с
квантильной функцией потерь) и квантильный градиентный бустинг (наша модель).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import features as F

Z80 = 1.2816  # квантиль N(0,1) для 80%-интервала
MIN_TRAIN = 15  # меньше наблюдений в обучении — ряд слишком короткий для ETS/ARIMA, берём скользящее среднее
GBM_PARAMS = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, max_iter=225)  # из model.ipynb

METHODS = ["Наивный", "Сезонный наивный", "Скользящее среднее 7", "ETS (простое сглаживание)",
           "ETS (Холт с затуханием)", "ARIMA", "SARIMAX (+план дня)", "LSTM", "Квантильный бустинг (наш)"]


# ───────────────────────────── данные и окна ─────────────────────────────
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Строки сотрудник × операция × день с номером ряда и позицией в ряду."""
    d = df.sort_values(["employee_id", "operation", "work_date"]).reset_index(drop=True)
    d["series"] = d.groupby(["employee_id", "operation"], observed=True).ngroup()
    d["pos"] = d.groupby("series").cumcount()
    return d


def rolling_windows(df: pd.DataFrame, start: str = "2026-01-01", k: int = 10) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """k последовательных тестовых окон (по рабочим дням) от `start` до конца данных: [начало, конец]."""
    days = np.array(sorted(df.loc[df.work_date >= pd.Timestamp(start), "work_date"].unique()))
    return [(pd.Timestamp(c[0]), pd.Timestamp(c[-1])) for c in np.array_split(days, k)]


def metrics(y, p, lo, hi) -> dict:
    return {"MAE": float(np.mean(np.abs(y - p))), "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
            "Покрытие 80%": float(np.mean((y >= lo) & (y <= hi)) * 100), "Ширина": float(np.mean(hi - lo))}


# ───────────────────────────── простые методы ─────────────────────────────
def _simple_point(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Точечные прогнозы простых методов для всех строк (по прошлым наблюдениям того же ряда)."""
    by = d.groupby("series")["rows_done"]
    naive = by.shift(1)
    # сезонный наивный: последнее прошлое наблюдение ряда в тот же день недели
    seas = d.groupby(["series", "dow"])["rows_done"].shift(1)
    ma7 = by.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    return {"Наивный": naive.to_numpy(), "Сезонный наивный": seas.fillna(naive).to_numpy(),
            "Скользящее среднее 7": ma7.to_numpy()}


def _with_empirical_interval(p, y, tr_mask, fallback):
    """Интервал из 10-го и 90-го процентилей ошибок метода на обучении; пропуски прогноза → запасной прогноз."""
    p = np.where(np.isnan(p), fallback, p)
    res = y[tr_mask] - p[tr_mask]
    q10, q90 = np.nanquantile(res, [0.1, 0.9])
    return p, p + q10, p + q90


# ───────────────────────────── ETS и ARIMA ─────────────────────────────
ARIMA_GRID = [(p, dd, q) for p, dd, q in itertools.product(range(3), range(2), range(3)) if p + q > 0]


def _best_order(y, x) -> tuple:
    """Порядок (p,d,q) с наименьшим AIC из сетки p, q ∈ {0,1,2}, d ∈ {0,1}."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    best = (np.inf, (1, 0, 0))
    for order in ARIMA_GRID:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                aic = SARIMAX(y, exog=x, order=order, trend="c" if order[1] == 0 else "n").fit(disp=False).aic
            if aic < best[0]:
                best = (aic, order)
        except Exception:
            continue
    return best[1]


def select_arima_orders(d: pd.DataFrame, before: pd.Timestamp, exog: bool) -> dict[int, tuple]:
    """Порядок каждого ряда — по AIC на данных до первого тестового окна (без взгляда в тест). Рядам, которых тогда
    ещё не было (новые сотрудники), порядок подбирается позже — в первом окне, где набралось достаточно истории."""
    orders = {}
    for sid, s in d[d.work_date < before].groupby("series"):
        if len(s) >= MIN_TRAIN:
            orders[sid] = _best_order(s["rows_done"].to_numpy(float),
                                      s[["rows_planned"]].to_numpy(float) if exog else None)
    return orders


def _ets_series(y_full, n_train, damped):
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    kw = dict(error="add", trend="add" if damped else None, damped_trend=damped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ETSModel(y_full[:n_train], **kw).fit(disp=False)
        sm = ETSModel(y_full, **kw).smooth(fit.params)
    sd = np.sqrt(np.mean(fit.resid ** 2))
    p = np.asarray(sm.fittedvalues)
    return p, p - Z80 * sd, p + Z80 * sd


def _arima_series(y_full, x_full, n_train, order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    trend = "c" if order[1] == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SARIMAX(y_full[:n_train], exog=None if x_full is None else x_full[:n_train], order=order,
                      trend=trend).fit(disp=False)
        full = fit.apply(y_full, exog=x_full)  # те же параметры, состояние — по всем фактам
        pr = full.get_prediction(start=1, end=len(y_full) - 1)  # прогноз на шаг вперёд для каждого наблюдения
    p = np.r_[np.nan, pr.predicted_mean]
    ci = np.asarray(pr.conf_int(alpha=0.2))
    return p, np.r_[np.nan, ci[:, 0]], np.r_[np.nan, ci[:, 1]]


def _per_series(d, tr_mask, use, fn):
    """Применяет метод к каждому ряду: обучение — строки ряда до окна, прогноз — для всех строк ряда."""
    p = np.full(len(d), np.nan)
    lo, hi = p.copy(), p.copy()
    for sid, idx in d[use].groupby("series").groups.items():
        idx = np.asarray(idx)
        n_train = int(tr_mask[idx].sum())
        if n_train < MIN_TRAIN:
            continue
        try:
            pp, ll, hh = fn(sid, idx, n_train)
        except Exception:
            continue
        p[idx], lo[idx], hi[idx] = pp, ll, hh
    return p, lo, hi


# ───────────────────────────── LSTM ─────────────────────────────
def _lstm(d, tr_mask, te_mask, window=14, epochs=40, seed=0):
    """Глобальная LSTM на всех рядах: на входе — последние `window` наблюдений ряда (выработка и план), сегодняшний
    план и операция; на выходе — квантили 0,1 / 0,5 / 0,9 (функция потерь «пинбол», как у бустинга)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    scale = 10.0
    ops = sorted(d["operation"].astype(str).unique())
    op_idx = d["operation"].astype(str).map({o: i for i, o in enumerate(ops)}).to_numpy()
    y = d["rows_done"].to_numpy(float) / scale
    plan = d["rows_planned"].to_numpy(float) / scale
    seq = np.zeros((len(d), window, 3), np.float32)  # выработка, план, есть ли наблюдение
    for _, idx in d.groupby("series").groups.items():
        idx = np.asarray(idx)
        for j in range(1, window + 1):
            src = idx[:-j]
            seq[idx[j:], window - j, 0] = y[src]
            seq[idx[j:], window - j, 1] = plan[src]
            seq[idx[j:], window - j, 2] = 1
    static = np.c_[plan, np.eye(len(ops))[op_idx]].astype(np.float32)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(3, 32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32 + static.shape[1], 32), nn.ReLU(), nn.Linear(32, 3))

        def forward(self, s, x):
            _, (h, _) = self.rnn(s)
            return self.head(torch.cat([h[-1], x], 1))

    qs = torch.tensor([0.1, 0.5, 0.9])
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    tr = np.where(tr_mask & (d["pos"].to_numpy() > 0))[0]
    S, X, Y = torch.tensor(seq[tr]), torch.tensor(static[tr]), torch.tensor(y[tr], dtype=torch.float32)
    for _ in range(epochs):
        perm = torch.randperm(len(tr))
        for b in range(0, len(tr), 256):
            i = perm[b:b + 256]
            out = net(S[i], X[i])
            err = Y[i, None] - out
            loss = torch.maximum(qs * err, (qs - 1) * err).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    te = np.where(te_mask)[0]
    with torch.no_grad():
        out = np.sort(net(torch.tensor(seq[te]), torch.tensor(static[te])).numpy(), axis=1) * scale
    p, lo, hi = (np.full(len(d), np.nan) for _ in range(3))
    lo[te], p[te], hi[te] = out[:, 0], out[:, 1], out[:, 2]
    return p, lo, hi


# ───────────────────────────── бустинг ─────────────────────────────
def _gbm(d, tr_mask, te_mask):
    cat = [c in F.CAT_FEATURES for c in F.FEATURES]
    tr = d[tr_mask]
    out = {}
    for q in (0.1, 0.5, 0.9):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, categorical_features=cat, random_state=0,
                                          **GBM_PARAMS).fit(tr[F.FEATURES], tr[F.TARGET])
        out[q] = m.predict(d.loc[te_mask, F.FEATURES])
    p, lo, hi = (np.full(len(d), np.nan) for _ in range(3))
    lo[te_mask] = np.minimum(out[0.1], out[0.5])
    p[te_mask] = out[0.5]
    hi[te_mask] = np.maximum(out[0.9], out[0.5])
    return p, lo, hi


# ───────────────────────────── одно окно ─────────────────────────────
def evaluate_window(d: pd.DataFrame, start, end, orders: dict, orders_x: dict, lstm: bool = True):
    """Все методы на одном окне: обучение — всё до `start`, тест — [start, end]. Возвращает метрики и прогнозы."""
    tr_mask = (d.work_date < start).to_numpy()
    te_mask = ((d.work_date >= start) & (d.work_date <= end)).to_numpy()
    use = (d.work_date <= end).to_numpy()  # будущее после окна не нужно никому
    y = d["rows_done"].to_numpy(float)
    preds = {}

    fb = F.baseline(d, d[tr_mask])  # запасной прогноз: скользящее среднее / средняя по операции
    for name, p in _simple_point(d).items():
        preds[name] = _with_empirical_interval(p, y, tr_mask, fb)
    ma_p, ma_lo, ma_hi = preds["Скользящее среднее 7"]

    def fill(p, lo, hi):  # короткие ряды и сбои → скользящее среднее
        miss = np.isnan(p)
        return np.where(miss, ma_p, p), np.where(miss, ma_lo, lo), np.where(miss, ma_hi, hi), miss

    for name, damped in (("ETS (простое сглаживание)", False), ("ETS (Холт с затуханием)", True)):
        p, lo, hi, miss = fill(*_per_series(d, tr_mask, use, lambda sid, idx, n: _ets_series(y[idx], n, damped)))
        preds[name] = (p, lo, hi)
        preds[name + "/fallback"] = miss
    x = d[["rows_planned"]].to_numpy(float)
    for ords, ex in ((orders, False), (orders_x, True)):  # новые ряды: порядок — по обучающей части этого окна
        for sid, s in d[tr_mask].groupby("series"):
            if sid not in ords and len(s) >= MIN_TRAIN:
                ords[sid] = _best_order(s["rows_done"].to_numpy(float),
                                        s[["rows_planned"]].to_numpy(float) if ex else None)
    for name, ords, ex in (("ARIMA", orders, False), ("SARIMAX (+план дня)", orders_x, True)):
        fn = lambda sid, idx, n, ords=ords, ex=ex: _arima_series(y[idx], x[idx] if ex else None, n, ords[sid])  # noqa: E731
        sub = use & d["series"].isin(list(ords)).to_numpy()
        p, lo, hi, miss = fill(*_per_series(d, tr_mask, sub, fn))
        preds[name] = (p, lo, hi)
        preds[name + "/fallback"] = miss
    if lstm:
        preds["LSTM"] = _lstm(d, tr_mask, te_mask)
    preds["Квантильный бустинг (наш)"] = _gbm(d, tr_mask, te_mask)

    rows = []
    for name in METHODS:
        if name not in preds:
            continue
        p, lo, hi = preds[name]
        m = metrics(y[te_mask], p[te_mask], lo[te_mask], hi[te_mask])
        fbk = preds.get(name + "/fallback")
        m["Доля запасного прогноза, %"] = float(fbk[te_mask].mean() * 100) if fbk is not None else 0.0
        rows.append({"Метод": name, **m})
    return pd.DataFrame(rows), {k: v for k, v in preds.items() if "/" not in k}, te_mask
