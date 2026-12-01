# %% [markdown]
# # Прогнозирование выработки рабочих тепличного комбината методами машинного обучения
#
# Ноутбук к курсовой работе. Данные — система учёта HortiCount, Блок Е (огурец, гибрид «Бьёрн», 77 рядов).
# Обучение — на синтетическом годе работы блока, откалиброванном по двум неделям реального пилота
# (`ml/synth/generate_year.py`); проверка — на скрытой «истине» генератора и на реальных днях пилота.
#
# Задача: утром каждого рабочего дня для каждого сотрудника и каждой операции спрогнозировать, сколько рядов он
# сделает (в эквиваленте полных рядов), и дать интервал «от … до …» (80%).

# %%
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from scipy import stats as st
import joblib

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from hc_ml import features as F

warnings.filterwarnings("ignore")
SYN, REAL = ROOT / "data" / "synth", ROOT / "data" / "real"
FIG, RES, MOD = ROOT / "figures", ROOT / "results", ROOT / "models"
for p in (FIG, RES, MOD):
    p.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
OPS = ["Сбор", "Обрыв листа", "Уход, прокрутка", "Приспуск"]
COL = {"Сбор": "#2E7DD1", "Обрыв листа": "#E5533D", "Уход, прокрутка": "#2FA3A0", "Приспуск": "#7B5AC4"}
summary = {}  # ключевые числа для текста курсовой


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close()

# %% [markdown]
# ## 1. Данные
# ### 1.1 Реальный пилот (обезличенная выгрузка с сервера, 14–30.10.2026)

# %%
ra = pd.read_csv(REAL / "assignments.csv", parse_dates=["a_started", "a_finished"])
rs = pd.read_csv(REAL / "shifts.csv")
rp = pd.read_csv(REAL / "positions.csv")
ra_act = ra[ra.status == "active"]
real_facts = ra_act[ra_act.percent_done.notna()]
summary["real"] = dict(assignments=len(ra), active=len(ra_act), facts=len(real_facts), employees=ra.employee.nunique(),
                       days=ra.work_date.nunique(), date_from=ra.work_date.min(), date_to=ra.work_date.max())
real_pct = real_facts.percent_done.where(real_facts.confirmed == "t", 0).value_counts(normalize=True).sort_index()
dur = (ra_act.a_finished - ra_act.a_started).dt.total_seconds() / 60
summary["real"]["batch_marked_share"] = float((dur.dropna() < 0.5).mean())
summary["real"]["median_minutes_honest"] = (
    ra_act.assign(m=dur)[(dur > 2) & (dur < 120)].groupby("operation").m.median().round(1).to_dict())
print(json.dumps(summary["real"], ensure_ascii=False, indent=1, default=str))
print(real_pct.round(3))

# %% [markdown]
# Важная особенность реальных данных: больше половины рядов отмечены «начал → закончил» быстрее чем за 30 секунд —
# сотрудники отмечают работу задним числом, пачкой. Поэтому время по ряду в реальных данных ненадёжно, и целевая
# переменная строится не по времени, а по проценту выполнения, который ставит бригадир.

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
d = dur.dropna().clip(upper=120)
ax.hist(d, bins=60, color="#7B8794")
ax.set_xlabel("Минут между «начал» и «ряд пройден»")
ax.set_ylabel("Нарядов")
ax.set_title(f"Пилот: {summary['real']['batch_marked_share']:.0%} рядов отмечены быстрее 30 секунд")
savefig("01_real_batch_marking")

# %% [markdown]
# ### 1.2 Синтетический год

# %%
sa = pd.read_csv(SYN / "dataset_assignments.csv")
ss = pd.read_csv(SYN / "shifts.csv")
gte = pd.read_csv(SYN / "ground_truth_employees.csv")
gta = pd.read_csv(SYN / "ground_truth_assignments.csv")
summary["synth"] = dict(assignments=len(sa), employees=sa.employee_id.nunique(), days=sa.work_date.nunique(),
                        date_from=sa.work_date.min(), date_to=sa.work_date.max())
print(summary["synth"])

# %% [markdown]
# ### 1.3 Сверка синтетики с реальностью

# %%
syn_pct = sa[sa.brigadier_decision.isin(["confirmed", "corrected", "rejected"])]
syn_pct = syn_pct.pct_final.fillna(0).value_counts(normalize=True).sort_index()
cmp = pd.DataFrame({"Пилот": real_pct, "Синтетика": syn_pct}).fillna(0)
cmp.index = [f"{int(i)}%" for i in cmp.index]
cmp.round(3).to_csv(RES / "calib_percent.csv")
syn_min = sa[(sa.net_minutes > 2) & (sa.net_minutes < 120)].groupby("operation").net_minutes.median().round(1)
calib_min = pd.DataFrame({"Пилот (честные отметки)": pd.Series(summary["real"]["median_minutes_honest"]),
                          "Синтетика": syn_min})
calib_min.to_csv(RES / "calib_minutes.csv")
print(cmp.round(3)); print(calib_min)

fig, ax = plt.subplots(figsize=(6.5, 3.2))
x = np.arange(len(cmp))
ax.bar(x - .2, cmp["Пилот"], .4, label="Пилот", color="#7B8794")
ax.bar(x + .2, cmp["Синтетика"], .4, label="Синтетика", color="#2E7DD1")
ax.set_xticks(x, cmp.index)
ax.set_ylabel("Доля фактов")
ax.set_yscale("log")
ax.set_title("Процент выполнения, выставленный бригадиром")
ax.legend()
savefig("02_calib_percent")

# %% [markdown]
# ## 2. Набор для обучения: сотрудник × операция × день

# %%
df = F.build(sa, ss)
df = df[df.rows_done.notna()].reset_index(drop=True)
skill = gte.set_index("employee_id").base_skill
df["true_skill"] = df.employee_id.map(skill)  # скрытая «истина»: только для проверки, не признак
summary["dataset"] = dict(rows=len(df), features=len(F.FEATURES))
print(df.shape)
df[F.FEATURES + [F.TARGET]].describe().T.round(2).to_csv(RES / "features_describe.csv")
df[F.FEATURES + [F.TARGET]].head()

# %% [markdown]
# ## 3. Разведочный анализ

# %%
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
for ax, op in zip(axes, OPS):
    x = df[df.operation == op]
    ax.hist(x.rows_done, bins=30, color=COL[op])
    ax.axvline(x.rows_planned.median(), color="k", ls="--", lw=1)
    ax.set_title(op)
    ax.set_xlabel("рядов за день")
axes[0].set_ylabel("сотрудник-дней")
savefig("03_target_hist")

w = df.groupby([pd.Grouper(key="work_date", freq="W"), "operation"], observed=True)
wr = (w.rows_done.sum() / w.rows_planned.sum()).unstack()
fig, ax = plt.subplots(figsize=(9, 3.2))
for op in OPS:
    ax.plot(wr.index, wr[op], color=COL[op], label=op)
ax.set_ylabel("сделано / план")
ax.set_title("Доля выполнения плана по неделям (пересадка — разрыв)")
ax.legend(ncol=4, fontsize=8)
savefig("04_weekly_ratio")

x = df.assign(t=pd.cut(df.days_in_system, [-1, 14, 30, 60, 120, 400], labels=["≤14", "15–30", "31–60", "61–120", ">120"]))
x["ratio"] = x.rows_done / x.rows_planned
tt = x.groupby("t", observed=True).ratio.mean()
dd = df.assign(ratio=df.rows_done / df.rows_planned).groupby("dow").ratio.mean()
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
axes[0].bar(tt.index.astype(str), tt.values, color="#2FA3A0")
axes[0].set_ylim(.8, 1.0)
axes[0].set_title("Стаж в системе, дней")
axes[0].set_ylabel("сделано / план")
axes[1].bar(["вс", "пн", "вт", "ср", "чт", "пт", "сб"], dd.values, color="#7B5AC4")
axes[1].set_ylim(.8, 1.0)
axes[1].set_title("День недели")
savefig("05_tenure_dow")

corr = df[NUM := F.NUM_FEATURES + [F.TARGET]].corr(numeric_only=True)[F.TARGET].drop(F.TARGET).sort_values()
corr.round(3).to_csv(RES / "corr_target.csv")
corr

# %% [markdown]
# ## 4. Разбиение по времени
# Обучение — до 30.06.2026, валидация (подбор гиперпараметров) — 01.07–15.08, тест — 16.08–04.10.
# Случайное разбиение здесь недопустимо: соседние дни одного сотрудника похожи, и модель «узнала» бы тест.

# %%
T1, T2 = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-16")
tr, va, te = df[df.work_date < T1], df[(df.work_date >= T1) & (df.work_date < T2)], df[df.work_date >= T2]
summary["split"] = {k: dict(rows=len(v), date_from=str(v.work_date.min().date()), date_to=str(v.work_date.max().date()))
                    for k, v in (("train", tr), ("valid", va), ("test", te))}
print(summary["split"])
X = lambda d: d[F.FEATURES]  # noqa: E731
cat_mask = [c in F.CAT_FEATURES for c in F.FEATURES]


def metrics(y, p, lo=None, hi=None):
    m = dict(MAE=np.mean(np.abs(y - p)), MAPE=np.mean(np.abs(y - p) / np.maximum(y, 1)) * 100,
             RMSE=np.sqrt(np.mean((y - p) ** 2)))
    if lo is not None:
        m["Покрытие 80%"] = np.mean((y >= lo) & (y <= hi)) * 100
        m["Ширина интервала"] = np.mean(hi - lo)
    return m

# %% [markdown]
# ## 5. Бейзлайн — скользящее среднее
# Прогноз = средняя выработка сотрудника по этой операции за 7 прошлых рабочих дней. Интервал — эмпирические
# 10-й и 90-й процентили ошибок бейзлайна на обучающей выборке.

# %%
b_tr = F.baseline(tr, tr)
res_q = np.quantile(tr.rows_done - b_tr, [.1, .9])
b_va, b_te = F.baseline(va, tr), F.baseline(te, tr)
base_va = metrics(va.rows_done.values, b_va, b_va + res_q[0], b_va + res_q[1])
base_te = metrics(te.rows_done.values, b_te, b_te + res_q[0], b_te + res_q[1])
pd.DataFrame({"valid": base_va, "test": base_te}).round(3)

# %% [markdown]
# ## 6. Градиентный бустинг с квантильной регрессией
# Три модели на одних признаках: квантили 0,1 / 0,5 / 0,9. Медиана — точечный прогноз, 0,1 и 0,9 — границы
# 80-процентного интервала. Функция потерь — pinball loss. Используется `HistGradientBoostingRegressor` (scikit-learn):
# гистограммный градиентный бустинг над деревьями решений, категориальные признаки — нативно.

# %%
grid = [dict(learning_rate=lr, max_leaf_nodes=nl, min_samples_leaf=ml)
        for lr in (.05, .1) for nl in (15, 31) for ml in (20, 60)]
search = []
for g in grid:
    m = HistGradientBoostingRegressor(loss="quantile", quantile=.5, max_iter=600, early_stopping=False,
                                      categorical_features=cat_mask, random_state=0, **g).fit(X(tr), tr.rows_done)
    search.append(dict(g, MAE=np.mean(np.abs(va.rows_done - m.predict(X(va))))))
search = pd.DataFrame(search).sort_values("MAE")
search.round(4).to_csv(RES / "grid_search.csv", index=False)
best = search.iloc[0][["learning_rate", "max_leaf_nodes", "min_samples_leaf"]].to_dict()
best = dict(learning_rate=float(best["learning_rate"]), max_leaf_nodes=int(best["max_leaf_nodes"]),
            min_samples_leaf=int(best["min_samples_leaf"]))
summary["best_params"] = dict(best)
search

# %%
# число итераций — по валидационной pinball loss медианной модели
m = HistGradientBoostingRegressor(loss="quantile", quantile=.5, max_iter=1, warm_start=True,
                                  categorical_features=cat_mask, random_state=0, **best)
curve = []
for it in range(25, 1001, 25):
    m.set_params(max_iter=it).fit(X(tr), tr.rows_done)
    curve.append((it, np.mean(np.abs(va.rows_done - m.predict(X(va))))))
curve = pd.DataFrame(curve, columns=["iter", "MAE"])
n_iter = int(curve.loc[curve.MAE.idxmin(), "iter"])
summary["best_params"]["max_iter"] = n_iter
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(curve.iter, curve.MAE, color="#2E7DD1")
ax.axvline(n_iter, color="k", ls="--", lw=1)
ax.set_xlabel("число деревьев")
ax.set_ylabel("MAE на валидации")
savefig("06_iterations")


def fit_q(data, q):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=n_iter, categorical_features=cat_mask,
                                         random_state=0, **best).fit(X(data), data.rows_done)


models_va = {q: fit_q(tr, q) for q in (.1, .5, .9)}
pv = {q: models_va[q].predict(X(va)) for q in models_va}
gbm_va = metrics(va.rows_done.values, pv[.5], pv[.1], pv[.9])

# финальные модели: обучение на train + valid, оценка на тесте
trva = pd.concat([tr, va])
models = {q: fit_q(trva, q) for q in (.1, .5, .9)}
pt = {q: models[q].predict(X(te)) for q in models}
lo, hi = np.minimum(pt[.1], pt[.5]), np.maximum(pt[.9], pt[.5])  # квантили не должны пересекаться
gbm_te = metrics(te.rows_done.values, pt[.5], lo, hi)
b_te2 = F.baseline(te, trva)
res_q2 = np.quantile(trva.rows_done - F.baseline(trva, trva), [.1, .9])
base_te = metrics(te.rows_done.values, b_te2, b_te2 + res_q2[0], b_te2 + res_q2[1])
comp = pd.DataFrame({"Бейзлайн (валид.)": base_va, "Бустинг (валид.)": gbm_va,
                     "Бейзлайн (тест)": base_te, "Бустинг (тест)": gbm_te}).round(3)
comp.to_csv(RES / "model_comparison.csv")
summary["comparison"] = comp.to_dict()
comp

# %%
by_op = []
for op in OPS:
    k = (te.operation == op).values
    y = te.rows_done.values[k]
    by_op.append(dict(Операция=op, Наблюдений=int(k.sum()), Средн_рядов=y.mean(),
                      MAE_бейзлайн=np.mean(np.abs(y - b_te2[k])), MAE_бустинг=np.mean(np.abs(y - pt[.5][k])),
                      Покрытие=np.mean((y >= lo[k]) & (y <= hi[k])) * 100))
by_op = pd.DataFrame(by_op).round(2)
by_op.to_csv(RES / "by_operation.csv", index=False)
by_op

# %%
# пример: один сотрудник, одна операция — факт, прогноз и интервал по дням теста
eid = te[te.operation == "Сбор"].groupby("employee_id").size().idxmax()
k = ((te.employee_id == eid) & (te.operation == "Сбор")).values
dts = te.work_date.values[k]
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.fill_between(dts, lo[k], hi[k], color="#2E7DD1", alpha=.18, label="интервал 80%")
ax.plot(dts, pt[.5][k], color="#2E7DD1", label="прогноз (медиана)")
ax.plot(dts, b_te2[k], color="#7B8794", ls="--", lw=1, label="бейзлайн")
ax.scatter(dts, te.rows_done.values[k], s=12, color="k", label="факт", zorder=3)
ax.set_ylabel("рядов за день")
ax.set_title("Сбор: прогноз для одного сотрудника на тестовом периоде")
ax.legend(ncol=4, fontsize=8)
savefig("07_example_employee")

# калибровка квантилей: доля факта ниже каждого квантиля
calib = {q: float(np.mean(te.rows_done.values <= pt[q]) * 100) for q in pt}
summary["quantile_calibration"] = calib
calib

# %% [markdown]
# ## 7. Какие признаки важны
# Перестановочная важность (permutation importance) на тесте для медианной модели: насколько вырастает ошибка,
# если перемешать значения признака.

# %%
pi = permutation_importance(models[.5], X(te), te.rows_done, n_repeats=5, random_state=0,
                            scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=F.FEATURES).sort_values()
imp.round(4).to_csv(RES / "importance.csv")
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.barh([F.LABELS[c] for c in imp.index], imp.values, color="#2E7DD1")
ax.set_xlabel("рост MAE при перемешивании признака")
savefig("08_importance")
imp.sort_values(ascending=False).head(8)

# %% [markdown]
# ## 8. Проверка на реальных днях пилота
# Модель, обученная только на синтетике, применяется к реальным дням Блока Е. Стаж в системе у реальных
# сотрудников маленький (пилот начался 14.10), истории почти нет — это проверка «холодного старта».

# %%
pos_by = rp.drop_duplicates("employee").set_index("employee").position
r = ra_act.copy()
r["employee_id"] = r.employee
r["position"] = r.employee.map(pos_by)
r["plants_recorded"] = r.plants
r["harvested_kg"] = r.kg
r["pct_final"] = r.percent_done.where(r.confirmed == "t", 0).where(r.percent_done.notna())
r["brigadier_decision"] = np.where(r.percent_done.isna(), "not_started", np.where(r.confirmed.isna(), "unchecked", "confirmed"))
planting, first_harvest = pd.Timestamp("2026-10-05"), pd.Timestamp("2026-10-24")
r["days_since_planting"] = (pd.to_datetime(r.work_date) - planting).dt.days
r["days_since_first_harvest"] = (pd.to_datetime(r.work_date) - first_harvest).dt.days
rs2 = rs.rename(columns={"employee": "employee_id"})
real_df = F.build(r, rs2)
# день считается «проверенным», если бригадир внёс факт хотя бы по половине плана
real_df = real_df[real_df.rows_done.notna()]
real_df = real_df[(real_df.rows_done > 0) | real_df.work_date.isin(r[r.percent_done.notna()].work_date.pipe(pd.to_datetime))]
checked_days = pd.to_datetime(r[r.percent_done.notna()].groupby("work_date").size().loc[lambda s: s > 20].index)
real_df = real_df[real_df.work_date.isin(checked_days)]
# в пилоте бывали дни, когда весь блок назначали одному человеку (проверка системы) — это не рабочая смена
NORM0 = {"Низовой овощевод (сбор, обрыв листа)": 6, "Верховой овощевод (уход, прокрутка)": 13,
         "Верховой овощевод (приспускание)": 38}
real_all = len(real_df)
real_df = real_df[real_df.rows_planned <= 2 * real_df.position.map(NORM0).astype(float)]
summary["real_filter"] = dict(checked_employee_days=real_all, kept=len(real_df))
for c in F.CAT_FEATURES:
    real_df[c] = pd.Categorical(real_df[c], categories=df[c].cat.categories)
if len(real_df):
    rp_ = {q: models[q].predict(X(real_df)) for q in models}
    rb = F.baseline(real_df, trva)
    real_m = pd.DataFrame({"Бейзлайн": metrics(real_df.rows_done.values, rb, rb + res_q2[0], rb + res_q2[1]),
                           "Бустинг": metrics(real_df.rows_done.values, rp_[.5], np.minimum(rp_[.1], rp_[.5]),
                                              np.maximum(rp_[.9], rp_[.5]))}).round(3)
    real_m.to_csv(RES / "real_check.csv")
    summary["real_check"] = dict(rows=len(real_df), days=int(real_df.work_date.nunique()), metrics=real_m.to_dict())
    print(summary["real_check"]["rows"], "сотрудник-дней,", summary["real_check"]["days"], "дней")
    real_m

# %% [markdown]
# ## 9. Применения модели
# ### 9.1 Персональные нормы и прогноз ФОТ
# Персональная норма — медианный прогноз выработки сотрудника при его обычном плане (типичная доля рядов должности:
# 6 у низовых, 13 на уходе, 26 на приспуске — ряды блока делятся между держателями) в типичный день теста, вместе
# с доп. рядами, которые он обычно берёт. План «по норме должности» (38 на приспуске) не используется: такого плана
# в данных не бывает, и модель не может его оценить. Проверка по «истине»: связь с истинным навыком.

# %%
RATE = {"Сбор": 0.50, "Обрыв листа": 0.75, "Приспуск": 0.29, "Уход, прокрутка": 0.96}
std_te = te.copy()
usual = trva.groupby("position", observed=True).rows_planned.median()
std_te["rows_planned"] = std_te.position.map(usual).astype(float)
std_te["p50"] = models[.5].predict(X(std_te))
std_te["p10"], std_te["p90"] = models[.1].predict(X(std_te)), models[.9].predict(X(std_te))
pn = (std_te.groupby(["employee_id", "operation"], observed=True)
      .agg(position=("position", "first"), norm=("rows_planned", "first"), personal=("p50", "median"),
           lo=("p10", "median"), hi=("p90", "median"), skill=("true_skill", "first"),
           days=("p50", "size")).reset_index())
pn = pn[pn.days >= 10]
pn["Отношение к норме"] = pn.personal / pn.norm
rho = st.spearmanr(pn.personal / pn.norm, pn.skill).statistic
summary["personal_norms"] = dict(employees=int(pn.employee_id.nunique()), spearman_with_true_skill=float(rho),
                                 ratio_min=float(pn["Отношение к норме"].min()), ratio_max=float(pn["Отношение к норме"].max()))
pn.round(2).to_csv(RES / "personal_norms.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 3.4))
for op in OPS:
    x = pn[pn.operation == op]
    ax.scatter(x.skill, x["Отношение к норме"], color=COL[op], label=op, s=22)
ax.set_xlabel("истинный навык сотрудника (скрыт от модели)")
ax.set_ylabel("персональная норма / обычный план")
ax.set_title(f"Персональные нормы и истинный навык: ρ Спирмена = {rho:.2f}")
ax.legend(fontsize=8)
savefig("09_personal_norms")

# прогноз ФОТ по неделям теста: сумма медиан ± нормальное приближение интервала. Ошибки внутри одного дня
# считаются полностью связанными (общая погода, урожай, нагрузка бригады): σ дня = Σσ сотрудников;
# между днями — независимыми: σ недели = √Σσ²дня. Предположение о независимости всех ошибок даёт слишком узкий
# интервал (проверено: факт попал в него лишь в 1 неделе из 7).
te_f = te.assign(p50=pt[.5], s=(hi - lo) / (2 * 1.2816))
te_f["rub_rate"] = te_f.plants_mean * te_f.operation.map(RATE).astype(float)
te_f["fact_rub"], te_f["pred_rub"], te_f["s_rub"] = te_f.rows_done * te_f.rub_rate, te_f.p50 * te_f.rub_rate, te_f.s * te_f.rub_rate
dy = te_f.groupby("work_date").agg(fact=("fact_rub", "sum"), pred=("pred_rub", "sum"), s=("s_rub", "sum")).reset_index()
wk = dy.groupby(pd.Grouper(key="work_date", freq="W-SUN")).agg(fact=("fact", "sum"), pred=("pred", "sum"),
                                                                 s=("s", lambda s: np.sqrt((s ** 2).sum())))
wk["lo"], wk["hi"] = wk.pred - 1.2816 * wk.s, wk.pred + 1.2816 * wk.s
wk["в интервале"] = (wk.fact >= wk.lo) & (wk.fact <= wk.hi)
wk["ошибка, %"] = (wk.pred - wk.fact) / wk.fact * 100
wk.round(0).to_csv(RES / "payroll_weekly.csv")
summary["payroll"] = dict(weeks=len(wk), mape=float(wk["ошибка, %"].abs().mean()), covered=int(wk["в интервале"].sum()),
                          total_fact=float(wk.fact.sum()), total_pred=float(wk.pred.sum()))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.errorbar(wk.index, wk.pred, yerr=[wk.pred - wk.lo, wk.hi - wk.pred], fmt="o", color="#2E7DD1", capsize=3, label="прогноз и интервал 80%")
ax.scatter(wk.index, wk.fact, color="k", marker="x", zorder=3, label="факт")
ax.set_ylabel("₽ за неделю (сдельная часть)")
ax.set_title("Прогноз фонда оплаты труда блока по неделям теста")
ax.legend(fontsize=8)
savefig("10_payroll")
wk.round(0)

# %% [markdown]
# ### 9.2 Распределение рядов по прогнозируемой скорости
# Симуляция на тестовых днях: ряды должности делятся (а) поровну, как сейчас, и (б) пропорционально прогнозной
# выработке каждого присутствующего — целыми рядами, как в приложении; для сравнения (в) — дробное деление,
# теоретический предел, недостижимый на практике (ряд не делят между людьми). Время окончания считается по **фактической** скорости сотрудника за тест
# (минут на ряд, по нарядам) — это «истина», которую модель не видела. Цель — чтобы бригада заканчивала вместе.

# %%
spd = sa[(sa.net_minutes > 0) & (pd.to_datetime(sa.work_date) >= T2)].groupby(["employee_id", "operation"]).net_minutes.mean()
SHIFT_START, BUDGET = 7.5, 440


def split_int(total, w):
    exact = total * np.asarray(w, float) / np.sum(w)
    n = np.floor(exact).astype(int)
    n[np.argsort(-(exact - n))[: total - n.sum()]] += 1
    return n.astype(float)

  # начало в 7:30, ~440 минут работы до конца смены
sim = []
for op in OPS:  # по каждой операции — своя бригада (держатели должности), ряды делятся между присутствующими
    for dt, day in std_te[std_te.operation == op].groupby("work_date"):
        if len(day) < 2:
            continue
        total = int(day.rows_planned.sum())
        mins = np.array([spd.get((e, op), np.nan) for e in day.employee_id])
        if np.isnan(mins).any():
            continue
        cap = day.p50.values
        # ряд неделим: доли округляются методом наибольшего остатка, как в приложении (weighted_split)
        equal, prop = split_int(total, np.ones(len(day))), split_int(total, cap)
        for scheme, rows in (("Поровну", equal), ("По прогнозу", prop), ("По прогнозу (дробно, предел)", total * cap / cap.sum())):
            finish = rows * mins
            sim.append(dict(operation=op, rows_per_person=total / len(day), date=dt, scheme=scheme,
                            spread=finish.max() - finish.min(), latest=finish.max()))
sim = pd.DataFrame(sim)
dist = sim.pivot_table(index=["operation"], columns="scheme", values="spread", aggfunc="mean")
dist.insert(0, "Рядов на человека", sim.groupby("operation").rows_per_person.mean())
dist = dist.reindex(OPS)[["Рядов на человека", "Поровну", "По прогнозу", "По прогнозу (дробно, предел)"]]
dist["Сокращение разброса, %"] = (1 - dist["По прогнозу"] / dist["Поровну"]) * 100
dist.round(1).to_csv(RES / "distribution_sim.csv")
summary["distribution"] = dist.round(1).to_dict()
fig, ax = plt.subplots(figsize=(7, 3.2))
x = np.arange(len(dist))
for k, (scheme, c) in enumerate((("Поровну", "#7B8794"), ("По прогнозу", "#2E7DD1"), ("По прогнозу (дробно, предел)", "#2FA3A0"))):
    ax.bar(x + (k - 1) * .27, dist[scheme], .27, color=c, label=scheme)
ax.set_xticks(x, [f"{op} ({dist.loc[op, 'Рядов на человека']:.0f} р./чел.)".replace(" (", "\n(") for op in dist.index],
              fontsize=8)
ax.set_ylabel("разброс окончания, мин")
ax.set_title("Насколько по-разному заканчивает бригада (средний день теста)")
ax.legend(fontsize=8)
savefig("11_distribution")
dist.round(1)

# %% [markdown]
# ### 9.3 Вероятность выполнить недельный план
# Каждое утро недели: факт за прошедшие дни + прогноз на оставшиеся (история сотрудников «заморожена» на утро
# прогноза). Сумма прогнозов приближается нормальным распределением; план считается выполненным, если сделано
# не меньше 95% запланированных рядов. Проверка — по реальному исходу недели.

# %%
TH = .95
hist_cols = [c for c in F.NUM_FEATURES if c.startswith("hist_")]
te_w = te.assign(week=te.work_date.dt.to_period("W-SUN"))
probs = []
for wkp, w in te_w.groupby("week"):
    days = sorted(w.work_date.unique())
    if len(days) < 6:
        continue
    plan = w.rows_planned.sum()
    outcome = w.rows_done.sum() / plan >= TH
    for i, d0 in enumerate(days):
        done = w[w.work_date < d0].rows_done.sum()
        fut = w[w.work_date >= d0].copy()
        snap = w[w.work_date == d0].set_index(["employee_id", "operation"])[hist_cols]
        idx = pd.MultiIndex.from_frame(fut[["employee_id", "operation"]].astype(str))
        snap.index = snap.index.set_levels([snap.index.levels[0].astype(str), snap.index.levels[1].astype(str)])
        frozen = snap.reindex(idx)
        fut.loc[:, hist_cols] = np.where(frozen.notna().values, frozen.values, fut[hist_cols].values)
        p = {q: models[q].predict(X(fut)) for q in (.1, .5, .9)}
        mu = done + p[.5].sum()
        s_i = pd.Series((p[.9] - p[.1]) / (2 * 1.2816), index=fut.work_date.values)
        sd = np.sqrt((s_i.groupby(level=0).sum() ** 2).sum())  # как для ФОТ: внутри дня связаны, между днями нет
        prob = 1 - st.norm.cdf(TH * plan, mu, sd) if sd > 0 else float(mu >= TH * plan)
        probs.append(dict(week=str(wkp), day=i + 1, prob=prob, outcome=int(outcome), ratio=w.rows_done.sum() / plan))
probs = pd.DataFrame(probs)
brier = float(((probs.prob - probs.outcome) ** 2).mean())
# наивный прогноз «вероятность = доля выполненных недель на обучении» — с ним сравниваем
w_tr = trva.groupby(trva.work_date.dt.to_period("W-SUN")).agg(d=("rows_done", "sum"), p=("rows_planned", "sum"))
base_rate = float((w_tr.d / w_tr.p >= TH).mean())
summary["week_plan_naive"] = dict(base_rate=base_rate, brier=float(((base_rate - probs.outcome) ** 2).mean()))
summary["week_plan"] = dict(weeks=int(probs.week.nunique()), threshold=TH, brier=brier,
                            weeks_done=int(probs.drop_duplicates("week").outcome.sum()))
probs.round(3).to_csv(RES / "week_plan_prob.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 3.2))
for wkp, x in probs.groupby("week"):
    ax.plot(x.day, x.prob, marker="o", ms=3, color="#2FA3A0" if x.outcome.iloc[0] else "#E5533D",
            label=f"{wkp[:10]} ({x.ratio.iloc[0]:.1%})")
ax.set_xlabel("день недели, на утро которого сделан прогноз")
ax.set_ylabel(f"P(выполнено ≥ {TH:.0%} плана)")
ax.set_ylim(-.03, 1.03)
ax.set_title("Вероятность выполнить недельный план (зелёный — выполнен, красный — нет)")
ax.legend(fontsize=7, ncol=2)
savefig("12_week_plan")
probs.pivot(index="week", columns="day", values="prob").round(2)

# %% [markdown]
# ## 10. Сохранение модели

# %%
cats = {c: list(df[c].cat.categories) for c in F.CAT_FEATURES}
joblib.dump(dict(models=models, features=F.FEATURES, categories=cats, params=summary["best_params"],
                 baseline_fallback=trva.groupby("operation", observed=True).rows_done.mean().to_dict(),
                 trained_until=str(trva.work_date.max().date())), MOD / "rows_forecast.pkl")
(RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1, default=str)[:3000])
