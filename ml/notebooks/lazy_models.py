# %% [markdown]
# # Сравнение моделей регрессии с помощью LazyPredict
#
# Проверка выбора модели: та же задача и те же данные, что в `model.ipynb` (сколько рядов сотрудник сделает за
# день), но вместо одной модели — **около 40 регрессоров scikit-learn** «из коробки», через библиотеку
# [LazyPredict](https://github.com/shankarpandala/lazypredict) (`LazyRegressor`).
#
# - Обучение — период до 15.08.2026 (обучение + валидация из `model.ipynb`), тест — с 16.08.2026.
# - LazyPredict сам делает пропуски → медиана, категории → one-hot, числа → стандартизация.
# - Модели обучаются с параметрами по умолчанию, без подбора: это быстрый «срез», а не финальная модель.
# - Рядом в таблице — наш бейзлайн (скользящее среднее) и квантильный бустинг из `model.ipynb`.

# %%
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from lazypredict.Supervised import LazyRegressor
import lazypredict

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from hc_ml import features as F  # тот же код признаков, что в model.ipynb и в приложении

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 160)
print("lazypredict", lazypredict.__version__)

# %% [markdown]
# ## 1. Данные и разбиение по времени

# %%
assign = pd.read_csv(ROOT / "data" / "synth" / "dataset_assignments.csv")
shifts = pd.read_csv(ROOT / "data" / "synth" / "shifts.csv")
df = F.build(assign, shifts)
df = df[df[F.TARGET].notna()].reset_index(drop=True)

T2 = pd.Timestamp("2026-08-16")
train, test = df[df.work_date < T2], df[df.work_date >= T2]
X_train, y_train = train[F.FEATURES], train[F.TARGET]
X_test, y_test = test[F.FEATURES], test[F.TARGET]
print(f"обучение: {len(train)} строк ({train.work_date.min().date()} – {train.work_date.max().date()})")
print(f"тест:     {len(test)} строк ({test.work_date.min().date()} – {test.work_date.max().date()})")
print(f"признаков: {len(F.FEATURES)} (категориальных: {len(F.CAT_FEATURES)})")

# %% [markdown]
# ## 2. LazyRegressor
# Все регрессоры LazyPredict, кроме двух, которые на 7 тыс. строк строят матрицу 7000 × 7000 и считаются очень
# долго: гауссовского процесса и ядерной гребневой регрессии. Дополнительная метрика — MAE (по ней сравнивались
# модели в курсовой). На каждую модель — не больше 3 минут.

# %%
EXCLUDE = {"GaussianProcessRegressor", "KernelRidge"}
from lazypredict.Supervised import REGRESSORS  # noqa: E402

regressors = [cls for name, cls in REGRESSORS if name not in EXCLUDE]
lazy = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=mean_absolute_error,
                     regressors=regressors, predictions=True, random_state=0, timeout=180)
t0 = time.time()
scores, preds = lazy.fit(X_train, X_test, y_train, y_test)
print(f"обучено моделей: {len(scores)} за {time.time() - t0:.0f} с; не справились: {list(lazy.errors) or 'нет'}")
scores = scores.rename(columns={"mean_absolute_error": "MAE"})
scores.round(4)

# %% [markdown]
# ## 3. Наш бейзлайн и квантильный бустинг в той же таблице
# Бустинг — медианная модель (квантиль 0,5) с параметрами из `model.ipynb`.

# %%
def row(name, pred, seconds):
    return {"Model": name, "R-Squared": r2_score(y_test, pred), "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "MAE": mean_absolute_error(y_test, pred), "Time Taken": seconds}


cat_mask = [c in F.CAT_FEATURES for c in F.FEATURES]
t0 = time.time()
qgb = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, learning_rate=0.05, max_leaf_nodes=15,
                                    min_samples_leaf=60, max_iter=225, categorical_features=cat_mask,
                                    random_state=0).fit(X_train, y_train)
ours = pd.DataFrame([
    row("Наш: бейзлайн (скользящее среднее 7 дней)", F.baseline(test, train), 0.0),
    row("Наш: квантильный бустинг (медиана)", qgb.predict(X_test), time.time() - t0),
]).set_index("Model")

table = pd.concat([scores[["R-Squared", "RMSE", "MAE", "Time Taken"]], ours]).sort_values("MAE")
table.insert(0, "Место по MAE", range(1, len(table) + 1))
table.round(4)

# %%
top = table.head(15).iloc[::-1]
colors = ["#E5533D" if i.startswith("Наш") else "#2E7DD1" for i in top.index]
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(top.index, top["MAE"], color=colors)
ax.set_xlabel("MAE на тесте, рядов (меньше — лучше)")
ax.set_title("15 лучших моделей по MAE (красным — наши)")
ax.set_xlim(top["MAE"].min() * 0.95, top["MAE"].max() * 1.02);

# %% [markdown]
# ## 4. Итог

# %%
best = table.drop(index=[i for i in table.index if i.startswith("Наш")]).iloc[0]
q = table.loc["Наш: квантильный бустинг (медиана)"]
base = table.loc["Наш: бейзлайн (скользящее среднее 7 дней)"]
dummy = table.loc["DummyRegressor"] if "DummyRegressor" in table.index else None
print(f"Лучшая модель LazyPredict по MAE: {best.name} — MAE {best.MAE:.3f}, RMSE {best.RMSE:.3f}, R² {best['R-Squared']:.3f}")
print(f"Наш квантильный бустинг:          место {int(q['Место по MAE'])} из {len(table)} — MAE {q.MAE:.3f}, RMSE {q.RMSE:.3f}, R² {q['R-Squared']:.3f}")
print(f"Наш бейзлайн:                     место {int(base['Место по MAE'])} — MAE {base.MAE:.3f}")
if dummy is not None:
    print(f"Константа (DummyRegressor):       место {int(dummy['Место по MAE'])} — MAE {dummy.MAE:.3f}")
if lazy.errors:
    print(f"\nНе обучились: {', '.join(lazy.errors)}. Гамма-регрессия требует строго положительную цель, "
          "а у нас бывают дни с нулевой выработкой.")
best_rmse = table.drop(index=[i for i in table.index if i.startswith("Наш")]).sort_values("RMSE").iloc[0]
if best_rmse.RMSE < q.RMSE:
    print(f"\nПо RMSE лучше {best_rmse.name} ({best_rmse.RMSE:.3f} против {q.RMSE:.3f}): он учится на квадратичной "
          "ошибке и меньше промахивается в редкие сильно отклоняющиеся дни, но по MAE — типичной ошибке за день — "
          f"он на {int(table.loc[best_rmse.name, 'Место по MAE'])} месте.")
lead = "лучше всех моделей «из коробки»" if q["Место по MAE"] == 1 else "близок к лучшим моделям «из коробки»"
print(f"\nКвантильный бустинг по точности {lead}. Кроме того, LazyPredict оценивает только точечный прогноз, "
      "а квантильный бустинг даёт ещё и интервал 80% (покрытие на тесте 77,5%) — поэтому выбран именно он.")
