"""Признаки для прогноза выработки: одна строка = сотрудник × операция × день.

Целевая переменная `rows_done` — сколько рядов сотрудник сделал за день по операции в «эквиваленте полных рядов»
(сумма подтверждённых бригадиром процентов / 100; отклонённый факт = 0). Признаки берутся только из того, что
известно утром дня прогноза: план (сколько рядов назначено), календарь и возраст культуры, стаж и явка, история
выработки за прошлые дни. Тот же код строит признаки и в ноутбуке, и в демо приложения.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
# подписи для графиков и текста
LABELS = {
    "operation": "Операция", "position": "Должность", "dow": "День недели", "month": "Месяц",
    "days_since_planting": "Дней от посадки", "days_since_first_harvest": "Дней от первого сбора",
    "rows_planned": "Рядов в утреннем плане", "plants_mean": "Растений в ряду (среднее)",
    "days_in_system": "Стаж в системе, дней", "streak_days": "Дней подряд без выходных",
    "absences_28d": "Отсутствий за 28 дней", "hist_n": "Дней истории по операции",
    "hist_done_7": "Выработка: среднее за 7 дней", "hist_done_28": "Выработка: среднее за 28 дней",
    "hist_ratio_7": "Доля плана: среднее за 7 дней", "hist_ratio_28": "Доля плана: среднее за 28 дней",
    "hist_extra_7": "Доп. рядов: среднее за 7 дней", "hist_ratio_all_28": "Доля плана по всем операциям, 28 дн.",
    "block_kg_per_plant_7": "Урожай блока, кг/растение за 7 дней", "rows_done": "Сделано рядов (цель)",
}


def employee_day(assign: pd.DataFrame) -> pd.DataFrame:
    """Наряды → строки сотрудник × операция × день.

    Ожидаемые колонки `assign`: work_date, employee_id, operation, position, assignment_type ('main'/'extra'),
    plants_recorded, pct_final (NaN = нет подтверждённого факта), brigadier_decision, harvested_kg,
    days_since_planting, days_since_first_harvest.
    """
    a = assign.copy()
    a["work_date"] = pd.to_datetime(a["work_date"])
    a["done"] = (a["pct_final"].fillna(0) / 100).where(a["brigadier_decision"] != "unchecked")
    a["is_main"] = (a["assignment_type"] == "main").astype(int)
    a["is_extra"] = 1 - a["is_main"]
    g = a.groupby(["work_date", "employee_id", "operation"], as_index=False).agg(
        position=("position", "first"),
        rows_planned=("is_main", "sum"),  # утренний план: только основные наряды
        rows_extra=("is_extra", "sum"),
        plants_mean=("plants_recorded", "mean"),
        rows_done=("done", lambda s: s.sum(min_count=len(s))),  # NaN, если хоть один факт не проверен
        kg=("harvested_kg", "sum"),
        plants_sum=("plants_recorded", "sum"),
        days_since_planting=("days_since_planting", "first"),
        days_since_first_harvest=("days_since_first_harvest", "first"),
    )
    g = g[g["rows_planned"] > 0].copy()  # прогноз делается для тех, у кого есть утренний план
    g["dow"] = (g["work_date"].dt.dayofweek + 1) % 7  # 0 = вс … 6 = сб, как в графике агронома
    g["month"] = g["work_date"].dt.month
    return g.sort_values(["work_date", "employee_id", "operation"]).reset_index(drop=True)


def attendance(shifts: pd.DataFrame) -> pd.DataFrame:
    """Смены → по сотруднику и дню: дней в системе, серия подряд отработанных дней, отсутствий за 28 дней."""
    s = shifts.copy()
    s["work_date"] = pd.to_datetime(s["work_date"])
    s["present"] = s["absent_marked_by"].isna() if "absent_marked_by" in s else ~s["absent"].astype(bool)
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
            # серия и отсутствия — по состоянию на утро: вчерашние значения
            "streak_days": streak.shift(1).fillna(0).values,
            "absences_28d": absent.shift(1).fillna(0).rolling(28, min_periods=1).sum().values,
        }))
    return pd.concat(out, ignore_index=True)


def add_history(g: pd.DataFrame) -> pd.DataFrame:
    """История выработки — только прошлые дни (сдвиг на 1), чтобы модель не «подсматривала» в сегодняшний факт."""
    g = g.sort_values(["employee_id", "operation", "work_date"]).copy()
    g["ratio"] = g["rows_done"] / g["rows_planned"]
    by = g.groupby(["employee_id", "operation"], group_keys=False)
    prev_done, prev_ratio, prev_extra = by["rows_done"].shift(1), by["ratio"].shift(1), by["rows_extra"].shift(1)
    key = [g["employee_id"], g["operation"]]
    g["hist_n"] = by.cumcount()
    g["hist_done_7"] = prev_done.groupby(key).transform(lambda s: s.rolling(7, min_periods=1).mean())
    g["hist_done_28"] = prev_done.groupby(key).transform(lambda s: s.rolling(28, min_periods=1).mean())
    g["hist_ratio_7"] = prev_ratio.groupby(key).transform(lambda s: s.rolling(7, min_periods=1).mean())
    g["hist_ratio_28"] = prev_ratio.groupby(key).transform(lambda s: s.rolling(28, min_periods=1).mean())
    g["hist_extra_7"] = prev_extra.groupby(key).transform(lambda s: s.rolling(7, min_periods=1).mean())
    # общая «добросовестность» сотрудника по всем операциям: доля выполнения плана за 28 прошлых дней
    d = g.groupby(["employee_id", "work_date"]).agg(done=("rows_done", "sum"), plan=("rows_planned", "sum"))
    d = d.reset_index().sort_values(["employee_id", "work_date"])
    d["r"] = d["done"] / d["plan"]
    d["hist_ratio_all_28"] = d.groupby("employee_id")["r"].transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())
    g = g.merge(d[["employee_id", "work_date", "hist_ratio_all_28"]], on=["employee_id", "work_date"], how="left")
    # урожайность блока: кг на растение при сборе за прошлые 7 дней (сбор тяжелее, когда урожай большой)
    h = g[g["operation"] == "Сбор"].groupby("work_date").agg(kg=("kg", "sum"), pl=("plants_sum", "sum"))
    h = (h["kg"] / h["pl"]).rename("kpp").to_frame()
    h = h.reindex(pd.date_range(h.index.min(), g["work_date"].max())) if len(h) else h
    h["block_kg_per_plant_7"] = h["kpp"].shift(1).rolling(7, min_periods=1).mean()
    g = g.merge(h[["block_kg_per_plant_7"]], left_on="work_date", right_index=True, how="left")
    return g.drop(columns=["ratio"]).sort_values(["work_date", "employee_id", "operation"]).reset_index(drop=True)


def build(assign: pd.DataFrame, shifts: pd.DataFrame) -> pd.DataFrame:
    g = employee_day(assign)
    att = attendance(shifts)
    g = g.merge(att, on=["employee_id", "work_date"], how="left")
    g = add_history(g)
    for c in CAT_FEATURES:
        g[c] = g[c].astype("category")
    return g


def baseline(df: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    """Бейзлайн — скользящее среднее выработки сотрудника по операции за 7 прошлых дней; новичку без истории —
    средняя по операции на обучающей выборке. Не больше утреннего плана с учётом обычных доп. рядов."""
    fallback = train.groupby("operation", observed=True)["rows_done"].mean()
    pred = df["hist_done_7"].fillna(df["operation"].map(fallback).astype(float))
    return pred.to_numpy()
