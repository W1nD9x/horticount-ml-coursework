# %% [markdown]
# # Модель прогноза выработки рабочих теплицы
#
# Утром для каждого сотрудника и каждой операции модель прогнозирует, **сколько рядов он сделает за день**
# (в эквиваленте полных рядов), и даёт **интервал 80%**: «от 5 до 6,6 ряда».
#
# - **Данные:** синтетический год работы Блока Е, откалиброванный по пилоту системы HortiCount
#   (`ml/synth/generate_year.py`); одна строка — сотрудник × операция × день.
# - **Бейзлайн:** скользящее среднее выработки сотрудника по операции за 7 прошлых дней.
# - **Модель:** градиентный бустинг над деревьями решений (`HistGradientBoostingRegressor`) с квантильной функцией
#   потерь — три модели для квантилей 0,1 / 0,5 / 0,9: медиана — прогноз, крайние — границы интервала.
# - **Проверка:** разбиение по времени (обучение → валидация → тест), MAE, MAPE, покрытие интервала.
#
# Ноутбук самодостаточный: код признаков — здесь же (тот же, что в `ml/hc_ml/features.py` и в приложении).

# %%
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
import joblib

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA = ROOT / "data" / "synth"
MODEL_PATH = ROOT / "models" / "rows_forecast.pkl"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Данные
# `dataset_assignments.csv` — наряды «ряд × операция × день × сотрудник» с решением бригадира (процент выполнения),
# `shifts.csv` — смены и отсутствия.

# %%
assign = pd.read_csv(DATA / "dataset_assignments.csv")
shifts = pd.read_csv(DATA / "shifts.csv")
print(f"нарядов: {len(assign):,}, смен: {len(shifts):,}, сотрудников: {assign.employee_id.nunique()}, "
      f"дней: {assign.work_date.nunique()} ({assign.work_date.min()} – {assign.work_date.max()})")
assign[["work_date", "operation", "position", "row_number", "plants_recorded", "assignment_type",
        "pct_final", "brigadier_decision", "harvested_kg"]].head()

# %% [markdown]
# ## 2. Признаки
# Целевая переменная `rows_done` — сумма подтверждённых бригадиром процентов за день / 100 (отклонённый факт = 0).
# Признаки — только то, что известно **утром** дня прогноза: утренний план, календарь и возраст культуры, стаж и
# явка, история выработки. Вся история сдвинута на один день, чтобы модель не «подсматривала» в сегодняшний факт.

# %%
CAT_FEATURES = ["operation", "position"]
NUM_FEATURES = [
    "dow", "month", "days_since_planting", "days_since_first_harvest",
    "rows_planned", "plants_mean",
    "days_in_system", "streak_days", "absences_28d",
    "hist_n", "hist_done_7", "hist_done_28", "hist_ratio_7", "hist_ratio_28", "hist_extra_7",
    "hist_ratio_all_28", "block_kg_per_plant_7",
]
FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "rows_done"


def employee_day(assign):
    """Наряды → строки сотрудник × операция × день."""
    a = assign.copy()
    a["work_date"] = pd.to_datetime(a["work_date"])
    a["done"] = (a["pct_final"].fillna(0) / 100).where(a["brigadier_decision"] != "unchecked")
    a["is_main"] = (a["assignment_type"] == "main").astype(int)
    a["is_extra"] = 1 - a["is_main"]
    g = a.groupby(["work_date", "employee_id", "operation"], as_index=False).agg(
        position=("position", "first"),
        rows_planned=("is_main", "sum"),            # утренний план: только основные наряды
        rows_extra=("is_extra", "sum"),
        plants_mean=("plants_recorded", "mean"),
        rows_done=("done", lambda s: s.sum(min_count=len(s))),  # NaN, если хоть один факт не проверен
        kg=("harvested_kg", "sum"),
        plants_sum=("plants_recorded", "sum"),
        days_since_planting=("days_since_planting", "first"),
        days_since_first_harvest=("days_since_first_harvest", "first"),
    )
    g = g[g["rows_planned"] > 0].copy()
    g["dow"] = (g["work_date"].dt.dayofweek + 1) % 7   # 0 = вс … 6 = сб, как в графике агронома
    g["month"] = g["work_date"].dt.month
    return g.sort_values(["work_date", "employee_id", "operation"]).reset_index(drop=True)


def attendance(shifts):
    """Смены → дней в системе, серия подряд отработанных дней, отсутствий за 28 дней (на утро)."""
    s = shifts.copy()
    s["work_date"] = pd.to_datetime(s["work_date"])
    s["present"] = s["absent_marked_by"].isna()
    out = []
    for eid, x in s.groupby("employee_id"):
        x = x.set_index("work_date").sort_index()
        days = pd.date_range(x.index.min(), x.index.max())
        pres = x["present"].reindex(days).fillna(False).astype(bool)
        absent = (~x["present"]).reindex(days).fillna(False).astype(int)
        streak = pres.astype(int).groupby((~pres).cumsum()).cumsum()
        out.append(pd.DataFrame({
            "employee_id": eid, "work_date": days,
            "days_in_system": (days - days[0]).days,
            "streak_days": streak.shift(1).fillna(0).values,
            "absences_28d": absent.shift(1).fillna(0).rolling(28, min_periods=1).sum().values,
        }))
    return pd.concat(out, ignore_index=True)


def add_history(g):
    """История выработки — только прошлые дни (сдвиг на 1)."""
    g = g.sort_values(["employee_id", "operation", "work_date"]).copy()
    g["ratio"] = g["rows_done"] / g["rows_planned"]
    by = g.groupby(["employee_id", "operation"], group_keys=False)
    prev_done, prev_ratio, prev_extra = by["rows_done"].shift(1), by["ratio"].shift(1), by["rows_extra"].shift(1)
    key = [g["employee_id"], g["operation"]]
    roll = lambda s, n: s.groupby(key).transform(lambda x: x.rolling(n, min_periods=1).mean())  # noqa: E731
    g["hist_n"] = by.cumcount()
    g["hist_done_7"], g["hist_done_28"] = roll(prev_done, 7), roll(prev_done, 28)
    g["hist_ratio_7"], g["hist_ratio_28"] = roll(prev_ratio, 7), roll(prev_ratio, 28)
    g["hist_extra_7"] = roll(prev_extra, 7)
    # доля выполнения плана по всем операциям за 28 прошлых дней
    d = g.groupby(["employee_id", "work_date"]).agg(done=("rows_done", "sum"), plan=("rows_planned", "sum"))
    d = d.reset_index().sort_values(["employee_id", "work_date"])
    d["r"] = d["done"] / d["plan"]
    d["hist_ratio_all_28"] = d.groupby("employee_id")["r"].transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    g = g.merge(d[["employee_id", "work_date", "hist_ratio_all_28"]], on=["employee_id", "work_date"], how="left")
    # урожайность блока: кг на растение при сборе за прошлые 7 дней
    h = g[g["operation"] == "Сбор"].groupby("work_date").agg(kg=("kg", "sum"), pl=("plants_sum", "sum"))
    h = (h["kg"] / h["pl"]).rename("kpp").to_frame()
    h = h.reindex(pd.date_range(h.index.min(), g["work_date"].max()))
    h["block_kg_per_plant_7"] = h["kpp"].shift(1).rolling(7, min_periods=1).mean()
    g = g.merge(h[["block_kg_per_plant_7"]], left_on="work_date", right_index=True, how="left")
    return g.drop(columns=["ratio"]).sort_values(["work_date", "employee_id", "operation"]).reset_index(drop=True)


def build_features(assign, shifts):
    g = employee_day(assign).merge(attendance(shifts), on=["employee_id", "work_date"], how="left")
    g = add_history(g)
    for c in CAT_FEATURES:
        g[c] = g[c].astype("category")
    return g


df = build_features(assign, shifts)
df = df[df[TARGET].notna()].reset_index(drop=True)
print(df.shape)
df[["work_date", "operation", "rows_planned", "hist_done_7", "hist_ratio_28", "days_in_system", TARGET]].head()

# %% [markdown]
# ## 3. Разбиение по времени
# Случайное разбиение недопустимо: соседние дни одного сотрудника похожи, и модель «узнала» бы тест.
# Обучение — до 30.06.2026, валидация (подбор гиперпараметров) — 01.07–15.08, тест — с 16.08.

# %%
T1, T2 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-16")
train, valid, test = df[df.work_date < T1], df[(df.work_date >= T1) & (df.work_date < T2)], df[df.work_date >= T2]
for name, part in (("обучение", train), ("валидация", valid), ("тест", test)):
    print(f"{name:10} {len(part):5} строк  {part.work_date.min().date()} – {part.work_date.max().date()}")


def metrics(y, p, lo=None, hi=None):
    m = {"MAE": np.mean(np.abs(y - p)), "MAPE, %": np.mean(np.abs(y - p) / np.maximum(y, 1)) * 100,
         "RMSE": np.sqrt(np.mean((y - p) ** 2))}
    if lo is not None:
        m["Покрытие 80%, %"] = np.mean((y >= lo) & (y <= hi)) * 100
        m["Ширина интервала"] = np.mean(hi - lo)
    return m

# %% [markdown]
# ## 4. Бейзлайн — скользящее среднее
# Прогноз — средняя выработка сотрудника по операции за 7 прошлых дней; у новичка без истории — средняя по операции.
# Интервал — 10-й и 90-й процентили ошибок бейзлайна на обучении.

# %%
def baseline(part, train):
    fallback = train.groupby("operation", observed=True)[TARGET].mean()
    return part["hist_done_7"].fillna(part["operation"].map(fallback).astype(float)).to_numpy()

# %% [markdown]
# ## 5. Модель — градиентный бустинг с квантильной регрессией
# Функция потерь «пинбол»: $L_\tau(y, q) = \tau\,(y-q)$ при $y \ge q$ и $(1-\tau)(q-y)$ при $y < q$.
# При $\tau = 0{,}5$ модель оценивает медиану, при $\tau = 0{,}1$ и $0{,}9$ — границы 80-процентного интервала.

# %%
CAT_MASK = [c in CAT_FEATURES for c in FEATURES]


class RowsForecast:
    """Три квантильные модели бустинга на одних признаках: p10 / p50 / p90."""

    QUANTILES = (0.1, 0.5, 0.9)

    def __init__(self, **params):
        self.params = params
        self.models = {}

    def fit(self, data):
        for q in self.QUANTILES:
            self.models[q] = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, categorical_features=CAT_MASK, random_state=0, **self.params,
            ).fit(data[FEATURES], data[TARGET])
        return self

    def predict(self, data):
        p = {q: m.predict(data[FEATURES]) for q, m in self.models.items()}
        lo = np.clip(np.minimum(p[0.1], p[0.5]), 0, None)  # квантили не должны пересекаться
        hi = np.maximum(p[0.9], p[0.5])
        return lo, np.clip(p[0.5], 0, None), hi

# %% [markdown]
# ### Подбор гиперпараметров
# Перебор по сетке для медианной модели на валидации, затем — число деревьев по кривой ошибки.

# %%
grid = [dict(learning_rate=lr, max_leaf_nodes=nl, min_samples_leaf=ml)
        for lr in (0.05, 0.1) for nl in (15, 31) for ml in (20, 60)]
rows = []
for g in grid:
    m = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=600, early_stopping=False,
                                      categorical_features=CAT_MASK, random_state=0, **g).fit(train[FEATURES], train[TARGET])
    rows.append({**g, "MAE на валидации": np.mean(np.abs(valid[TARGET] - m.predict(valid[FEATURES])))})
search = pd.DataFrame(rows).sort_values("MAE на валидации").reset_index(drop=True)
best = {k: (float(v) if k == "learning_rate" else int(v)) for k, v in search.iloc[0][list(grid[0])].items()}
search.round(4)

# %%
m = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, max_iter=1, warm_start=True,
                                  categorical_features=CAT_MASK, random_state=0, **best)
curve = []
for it in range(25, 1001, 25):
    m.set_params(max_iter=it).fit(train[FEATURES], train[TARGET])
    curve.append((it, np.mean(np.abs(valid[TARGET] - m.predict(valid[FEATURES])))))
curve = pd.DataFrame(curve, columns=["деревьев", "MAE"])
best["max_iter"] = int(curve.loc[curve.MAE.idxmin(), "деревьев"])
print("лучшие параметры:", best)
ax = curve.plot(x="деревьев", y="MAE", legend=False, figsize=(6, 3), color="#2E7DD1")
ax.axvline(best["max_iter"], color="k", ls="--", lw=1)
ax.set_ylabel("MAE на валидации");

# %% [markdown]
# ## 6. Обучение и проверка на тесте
# Финальная модель обучается на обучении + валидации и проверяется на тесте, которого она не видела.

# %%
train_valid = pd.concat([train, valid])
model = RowsForecast(**best).fit(train_valid)
lo, p50, hi = model.predict(test)

b = baseline(test, train_valid)
res = np.quantile(train_valid[TARGET] - baseline(train_valid, train_valid), [0.1, 0.9])
comparison = pd.DataFrame({
    "Бейзлайн": metrics(test[TARGET].values, b, b + res[0], b + res[1]),
    "Бустинг": metrics(test[TARGET].values, p50, lo, hi),
}).round(3)
print(f"бустинг точнее бейзлайна на {(1 - comparison.loc['MAE', 'Бустинг'] / comparison.loc['MAE', 'Бейзлайн']) * 100:.0f}% по MAE")
comparison

# %%
# калибровка: доля фактов ниже прогноза каждого квантиля (должно быть ≈ 10%, 50%, 90%)
y = test[TARGET].values
pd.Series({"ниже p10": np.mean(y <= lo), "ниже p50": np.mean(y <= p50), "ниже p90": np.mean(y <= hi)}).mul(100).round(1)

# %%
by_op = pd.DataFrame([
    {"операция": op, "наблюдений": int(k.sum()), "MAE бейзлайна": np.mean(np.abs(y[k] - b[k])),
     "MAE бустинга": np.mean(np.abs(y[k] - p50[k])), "покрытие, %": np.mean((y[k] >= lo[k]) & (y[k] <= hi[k])) * 100}
    for op in test.operation.cat.categories for k in [(test.operation == op).values]
]).round(2)
by_op

# %%
# прогноз и интервал для одного сотрудника на тестовом периоде
eid = test[test.operation == "Сбор"].groupby("employee_id").size().idxmax()
k = ((test.employee_id == eid) & (test.operation == "Сбор")).values
dts = test.work_date.values[k]
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.fill_between(dts, lo[k], hi[k], color="#2E7DD1", alpha=.18, label="интервал 80%")
ax.plot(dts, p50[k], color="#2E7DD1", label="прогноз (медиана)")
ax.plot(dts, b[k], color="#7B8794", ls="--", lw=1, label="бейзлайн")
ax.scatter(dts, y[k], s=12, color="k", label="факт", zorder=3)
ax.set_ylabel("рядов за день")
ax.set_title("Сбор: прогноз для одного сотрудника")
ax.legend(ncol=4, fontsize=8);

# %% [markdown]
# ## 7. Какие признаки важны
# Перестановочная важность: насколько растёт ошибка медианной модели на тесте, если перемешать признак.

# %%
pi = permutation_importance(model.models[0.5], test[FEATURES], test[TARGET], n_repeats=5, random_state=0,
                            scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
imp.plot.barh(figsize=(6, 4.5), color="#2E7DD1").set_xlabel("рост MAE при перемешивании");

# %% [markdown]
# ## 8. Сохранение модели
# Файл в том же формате, что читает приложение HortiCount (`backend/app/services/forecast.py`).

# %%
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(dict(models=model.models, features=FEATURES,
                 categories={c: list(df[c].cat.categories) for c in CAT_FEATURES},
                 params=best,
                 baseline_fallback=train_valid.groupby("operation", observed=True)[TARGET].mean().to_dict(),
                 trained_until=str(train_valid.work_date.max().date())), MODEL_PATH)
print("сохранено:", MODEL_PATH.relative_to(ROOT))

# %% [markdown]
# ## 9. Как это выглядит для бригадира
# Прогноз на последний день теста: у каждого — план и «сделает от … до …».

# %%
saved = joblib.load(MODEL_PATH)
day = test[test.work_date == test.work_date.max()].copy()
p = {q: m.predict(day[saved["features"]]) for q, m in saved["models"].items()}
day["прогноз"] = [f"{a:.1f}–{c:.1f} (медиана {m_:.1f})" for a, m_, c in
                  zip(np.minimum(p[0.1], p[0.5]), p[0.5], np.maximum(p[0.9], p[0.5]))]
day["вряд ли успеет"] = np.maximum(p[0.9], p[0.5]) < day["rows_planned"] - 0.25
day[["operation", "rows_planned", "прогноз", "вряд ли успеет", TARGET]].rename(
    columns={"operation": "операция", "rows_planned": "план", TARGET: "факт"}).head(12)
