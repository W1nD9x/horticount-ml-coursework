# %% [markdown]
# # Методы временных рядов против квантильного бустинга: кросс-валидация на 10 окнах
#
# Задача та же, что в `model.ipynb`: утром спрогнозировать, сколько рядов сотрудник сделает за день по операции,
# и дать интервал 80%. Каждая пара «сотрудник × операция» — это **временной ряд** его дневной выработки, поэтому
# естественно сравнить нашу модель с методами, созданными именно для рядов.
#
# **Чем проверка отличается от `model.ipynb`.** Там было одно разбиение: обучение → валидация → тест (последние
# полтора месяца). Один тестовый период может оказаться «удачным» или «неудачным» для модели. Здесь —
# **кросс-валидация со скользящим началом прогноза** (rolling origin, в scikit-learn — `TimeSeriesSplit`):
# 10 последовательных тестовых окон с января по сентябрь, и в каждом модель учится только на том, что было **до**
# окна. Итог — среднее и разброс метрик по 10 окнам.
#
# Обычная 10-кратная кросс-валидация (`KFold`) с перемешиванием для рядов не подходит: модель учится на днях
# **после** тестового и на соседях тестового дня — это утечка, ошибка получается заниженной (раздел 6 это показывает).

# %%
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from hc_ml import features as F
from hc_ml import ts_compare as T

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 170)

# %% [markdown]
# ## 1. Данные: 43 временных ряда «сотрудник × операция»

# %%
assign = pd.read_csv(ROOT / "data" / "synth" / "dataset_assignments.csv")
shifts = pd.read_csv(ROOT / "data" / "synth" / "shifts.csv")
df = F.build(assign, shifts)
d = T.prepare(df[df[F.TARGET].notna()])
lengths = d.groupby("series").size()
print(f"рядов: {d.series.nunique()}, длина ряда: от {lengths.min()} до {lengths.max()} наблюдений (медиана {int(lengths.median())})")
print(f"рабочих дней: {d.work_date.nunique()} ({d.work_date.min().date()} – {d.work_date.max().date()}); "
      "в апреле–мае перерыв 15 дней — пересадка между оборотами")

# пример: ряды одного сотрудника
eid = d.groupby("employee_id").size().idxmax()
fig, ax = plt.subplots(figsize=(10, 3))
for op, s in d[d.employee_id == eid].groupby("operation", observed=True):
    ax.plot(s.work_date, s.rows_done, lw=1, label=op)
ax.set_ylabel("рядов за день")
ax.set_title("Временные ряды выработки одного сотрудника")
ax.legend(fontsize=8);

# %% [markdown]
# ## 2. Десять окон кросс-валидации
# Тестовые окна идут подряд по рабочим дням с 01.01.2026 до конца данных; октябрь–декабрь — минимальная история.
# В окне k модель обучается на всём до начала окна (расширяющееся окно обучения) и прогнозирует каждый день окна на
# шаг вперёд — зная факты по вчерашний день, как утром в реальной работе.

# %%
windows = T.rolling_windows(d, start="2026-01-01", k=10)
pd.DataFrame([{"окно": i + 1, "тест с": a.date(), "тест по": b.date(),
               "обучение: строк": int((d.work_date < a).sum()),
               "тест: строк": int(((d.work_date >= a) & (d.work_date <= b)).sum())}
              for i, (a, b) in enumerate(windows)]).set_index("окно")

# %% [markdown]
# ## 3. Методы
#
# | Метод | Как прогнозирует | Интервал 80% |
# |---|---|---|
# | Наивный | как в прошлый раз | 10-й и 90-й процентили ошибок на обучении |
# | Сезонный наивный | как в прошлый такой же день недели | так же |
# | Скользящее среднее 7 | среднее за 7 прошлых наблюдений (наш бейзлайн) | так же |
# | ETS (простое сглаживание) | экспоненциальное сглаживание уровня ряда | из модели (±1,28 σ) |
# | ETS (Холт с затуханием) | уровень + затухающий тренд | из модели |
# | ARIMA | ARIMA(p,d,q), порядок по AIC: p, q ∈ {0,1,2}, d ∈ {0,1} | из модели |
# | SARIMAX (+план дня) | ARIMA с планом дня как внешним регрессором | из модели |
# | LSTM | рекуррентная нейросеть на всех рядах сразу: 14 прошлых наблюдений + план + операция; функция потерь «пинбол» | квантили 0,1 и 0,9 |
# | Квантильный бустинг (наш) | 19 признаков (история, план, стаж, явка, календарь) | квантили 0,1 и 0,9 |
#
# ETS и ARIMA оцениваются по каждому ряду отдельно. Порядок ARIMA выбирается по AIC на данных до первого окна
# (для рядов новых сотрудников — в первом окне, где у них набралось 15 наблюдений), коэффициенты переоцениваются в
# каждом окне. Ряду, у которого в обучении меньше 15 наблюдений (новичок), ETS/ARIMA оценить не на чем — для него
# берётся скользящее среднее; доля таких прогнозов показана в таблице.

# %% [markdown]
# ## 4. Прогон по 10 окнам

# %%
t0 = time.time()
orders = T.select_arima_orders(d, windows[0][0], exog=False)
orders_x = T.select_arima_orders(d, windows[0][0], exog=True)
print(f"порядки ARIMA подобраны для {len(orders)} рядов за {time.time() - t0:.0f} с")

per_window = []
for i, (a, b) in enumerate(windows, 1):
    t = time.time()
    m, _, te = T.evaluate_window(d, a, b, orders, orders_x)
    m.insert(0, "окно", i)
    per_window.append(m)
    print(f"окно {i:2}: {a.date()} – {b.date()}, {te.sum():4} прогнозов, {time.time() - t:4.0f} с")
per_window = pd.concat(per_window, ignore_index=True)

# %% [markdown]
# ## 5. Результаты
# ### Средние по 10 окнам (± стандартное отклонение между окнами)

# %%
agg = per_window.groupby("Метод").agg(
    MAE=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE=("RMSE", "mean"),
    coverage=("Покрытие 80%", "mean"), width=("Ширина", "mean"), fallback=("Доля запасного прогноза, %", "mean"),
).reindex(T.METHODS).sort_values("MAE")
summary = pd.DataFrame({
    "MAE (± разброс)": [f"{r.MAE:.3f} ± {r.MAE_std:.3f}" for r in agg.itertuples()],
    "RMSE": agg.RMSE.round(3),
    "Покрытие 80%, %": agg.coverage.round(1),
    "Ширина интервала": agg.width.round(2),
    "Запасной прогноз, %": agg.fallback.round(1),
}, index=agg.index)
summary.insert(0, "Место", range(1, len(summary) + 1))
summary

# %%
mae = per_window.pivot(index="окно", columns="Метод", values="MAE")[agg.index]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
ours = "Квантильный бустинг (наш)"
colors = ["#E5533D" if c == ours else "#2E7DD1" for c in mae.columns]
bp = axes[0].boxplot([mae[c] for c in mae.columns], orientation="horizontal", tick_labels=list(mae.columns),
                     patch_artist=True)
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(.5)
axes[0].invert_yaxis()
axes[0].set_xlabel("MAE по окнам, рядов")
axes[0].set_title("Разброс ошибки по 10 окнам")
line_colors = {ours: "#E5533D", "LSTM": "#7B5AC4", "ETS (простое сглаживание)": "#2FA3A0",
               "SARIMAX (+план дня)": "#2E7DD1", "Скользящее среднее 7": "#7B8794"}
for c in mae.columns:
    if c in line_colors:
        axes[1].plot(mae.index, mae[c], marker="o", ms=3, lw=2.2 if c == ours else 1.2,
                     color=line_colors[c], label=c)
axes[1].set_xlabel("окно")
axes[1].set_ylabel("MAE, рядов")
axes[1].set_xticks(mae.index)
axes[1].set_title("Ошибка по окнам (окно 5 — начало нового оборота)")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(ROOT / "figures" / "13_ts_cv.png", dpi=200, bbox_inches="tight");

# %%
# в скольких окнах каждый метод был лучшим по MAE
wins = mae.idxmin(axis=1).value_counts().reindex(mae.columns, fill_value=0).rename("побед по MAE (из 10)")
wins.to_frame()

# %% [markdown]
# ### Значима ли разница? Парный критерий Уилкоксона по 10 окнам
# Для каждого метода сравниваем его MAE с MAE нашей модели в тех же окнах. p < 0,05 — разница статистически значима
# (на 10 окнах нужен устойчивый перевес почти в каждом окне).

# %%
tests = []
for c in mae.columns:
    if c == ours:
        continue
    diff = mae[c] - mae[ours]
    p = wilcoxon(mae[c], mae[ours]).pvalue
    tests.append({"Метод": c, "MAE метода − MAE бустинга (среднее)": round(diff.mean(), 3),
                  "окон, где бустинг точнее": int((diff > 0).sum()), "p-value": round(p, 4),
                  "вывод": ("бустинг точнее" if diff.mean() > 0 else "метод точнее") + (", значимо" if p < 0.05 else ", незначимо")})
pd.DataFrame(tests).set_index("Метод")

# %% [markdown]
# ## 6. Почему не обычная 10-кратная кросс-валидация
# Тот же бустинг, но `KFold(10, shuffle=True)` по тем же строкам (январь–сентябрь): обучение получает дни после
# тестового и соседние дни того же сотрудника.

# %%
cat = [c in F.CAT_FEATURES for c in F.FEATURES]
pool = d[d.work_date >= windows[0][0]].reset_index(drop=True)
history = d[d.work_date < windows[0][0]]
kf_mae = []
for tr_idx, te_idx in KFold(10, shuffle=True, random_state=0).split(pool):
    tr = pd.concat([history, pool.iloc[tr_idx]])
    m = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, categorical_features=cat, random_state=0,
                                      **T.GBM_PARAMS).fit(tr[F.FEATURES], tr[F.TARGET])
    te = pool.iloc[te_idx]
    kf_mae.append(np.mean(np.abs(te[F.TARGET] - m.predict(te[F.FEATURES]))))
ts_mae = mae[ours]
pd.DataFrame({"MAE (среднее по 10)": [np.mean(kf_mae), ts_mae.mean()],
              "разброс": [np.std(kf_mae, ddof=1), ts_mae.std()]},
             index=["KFold с перемешиванием (утечка)", "скользящее начало (честно)"]).round(3)

# %% [markdown]
# ## 7. Итог

# %%
best = agg.index[0]
r_ours = summary.loc[ours]
print(f"Лучший по средней MAE на 10 окнах: {best} — {summary.loc[best, 'MAE (± разброс)']}")
print(f"Квантильный бустинг (наш): место {r_ours['Место']} из {len(summary)} — MAE {r_ours['MAE (± разброс)']}, "
      f"покрытие интервала {r_ours['Покрытие 80%, %']}%")
best_ts = next(m for m in agg.index if m not in (ours, "LSTM"))
print(f"Лучший классический метод рядов: {best_ts} — {summary.loc[best_ts, 'MAE (± разброс)']}, "
      f"покрытие {summary.loc[best_ts, 'Покрытие 80%, %']}%")
print(f"Бейзлайн (скользящее среднее): {summary.loc['Скользящее среднее 7', 'MAE (± разброс)']}")
print(f"\nОбычный KFold с перемешиванием показал бы MAE {np.mean(kf_mae):.3f} вместо честных {ts_mae.mean():.3f} — "
      f"на {(1 - np.mean(kf_mae) / ts_mae.mean()) * 100:.0f}% оптимистичнее из-за утечки соседних дней.")

tt = pd.DataFrame(tests).set_index("Метод")
sig = [m for m in tt.index if tt.loc[m, "p-value"] < 0.05]
close = [m for m in tt.index if m not in sig]
print(f"\nЗначимо (Уилкоксон, p < 0,05) бустинг точнее: {', '.join(sig) or 'ни одного'}.")
print(f"Разница незначима с: {', '.join(close) or '—'} — на 10 окнах эти методы с бустингом на равных.")
print(f"Интервал 80%: у бустинга покрытие {r_ours['Покрытие 80%, %']}% (немного занижен), у классических методов и "
      "LSTM — 80–82%, то есть их интервалы откалиброваны чуть лучше.")
print("Оговорка: параметры бустинга подобраны на данных по 15.08.2026 (валидация в model.ipynb), это захватывает "
      "окна 7–9 и даёт ему небольшое преимущество; LSTM и ETS/ARIMA не настраивались, кроме выбора порядка по AIC.")

# %%
# сохраняем таблицы для текста курсовой
(ROOT / "results").mkdir(exist_ok=True)
per_window.round(4).to_csv(ROOT / "results" / "ts_per_window.csv", index=False)
summary.to_csv(ROOT / "results" / "ts_summary.csv")
pd.DataFrame(tests).to_csv(ROOT / "results" / "ts_wilcoxon.csv", index=False)
import json  # noqa: E402
(ROOT / "results" / "ts_extra.json").write_text(json.dumps({
    "windows": [[str(a.date()), str(b.date())] for a, b in windows],
    "series": int(d.series.nunique()),
    "kfold_mae": float(np.mean(kf_mae)), "kfold_std": float(np.std(kf_mae, ddof=1)),
    "rolling_mae": float(ts_mae.mean()), "rolling_std": float(ts_mae.std()),
    "wins": {k: int(v) for k, v in wins.items()},
}, ensure_ascii=False, indent=1), encoding="utf-8")
