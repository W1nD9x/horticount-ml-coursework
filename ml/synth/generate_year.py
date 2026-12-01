"""Синтетический год работы «Блока Е» для курсовой по машинному обучению.

Копия backend/synth_block_e.py, перенастроенная под РЕАЛЬНЫЙ Блок Е (данные прода на 01.11.2026) и откалиброванная
по обезличенной выгрузке двух недель пилота (ml/data/real/, см. ml/README.md):
  • 77 рядов, посажено до 698 растений в ряд (в среднем ~683 после выпада), площадь 21 851 м²;
  • должности и нормы как в системе: низовой (сбор, обрыв листа) 6 рядов/день, верховой (уход, прокрутка) 13,
    верховой (приспускание) 38 → штат 13 + 6 + 3 = 22 держателя (+ текучка);
  • график как у агронома: Сбор — ежедневно; Обрыв листа и Приспуск — пн, вт, чт, пт; Уход, прокрутка — пн–сб;
  • год = два оборота перед текущим реальным: «Осень-зима 2025-2026» и «Весна-лето 2026», между ними и после —
    пересадка (работ нет); реальный оборот «Осень-зима 2026-2027» (посадка 05.10.2026) идёт следом;
  • процент выполнения ставит бригадир (как в коде): шаг 25%, ~1,7% фактов отклонено, правки — редкость;
  • время на ряд подобрано так, чтобы средний опытный сотрудник в загруженный день укладывался примерно в норму.

НЕ трогает базу: пишет CSV с теми же таблицами и колонками, что и приложение, и плоские наборы для анализа.

Запуск:  python generate_year.py [--start 2025-10-06] [--end 2026-10-04] [--seed 20261101] [--out ../data/synth]
Скрытые «истинные» величины (навык, реальный процент, реальное число растений) — только в файлах ground_truth_*.csv.
"""
import argparse
import csv
import math
import os
import random
import uuid
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Moscow")

# ───────────────────────── конфигурация блока ─────────────────────────
BLOCK_NAME, CROP, HYBRID = "Блок Е", "Огурец", "Бьёрн"
ROWS, PLANTS_PER_ROW = 77, 698  # посажено в ряд при посадке (потолок для пересчёта)
AREA_M2 = 21851.0
# обороты культуры: посев, посадка, первый сбор, ликвидация, план кг/м²; вне оборота (пересадка) работ нет
TURNOVERS = [
    dict(name="Осень-зима 2025-2026", sowing=date(2025, 9, 15), planting=date(2025, 10, 6),
         first_harvest=date(2025, 10, 25), liquidation=date(2026, 4, 17), plan=36.6),
    dict(name="Весна-лето 2026", sowing=date(2026, 4, 6), planting=date(2026, 4, 27),
         first_harvest=date(2026, 5, 16), liquidation=date(2026, 9, 25), plan=44.0),
]
PLANTING = TURNOVERS[0]["planting"]
# с какого дня оборота идёт операция (от посадки); сбор и обрыв листа — с первого сбора
OP_FROM_PLANTING = {"Уход, прокрутка": 5, "Приспуск": 21}

# имя, цвет, режим оплаты, мин. время ряда (мин), начало по плану
OPERATIONS = {
    "Сбор": dict(color="#2E7DD1", mode="flat", min_row=8, start="07:30"),
    "Обрыв листа": dict(color="#E5533D", mode="flat", min_row=6, start="08:00"),
    "Приспуск": dict(color="#7B5AC4", mode="flat", min_row=5, start="07:30"),
    "Уход, прокрутка": dict(color="#2FA3A0", mode="flat", min_row=10, start="07:30"),
}
# расценки Блока Е, ₽ за растение (как в системе на 14.10.2026)
RATES = {"Сбор": 0.50, "Обрыв листа": 0.75, "Приспуск": 0.29, "Уход, прокрутка": 0.96}
# 0=вс … 6=сб, как в графике агронома; (операция, частота, дни, дата разовой работы)
SCHEDULE = [
    ("Сбор", "weekly", [0, 1, 2, 3, 4, 5, 6], None),
    ("Обрыв листа", "weekly", [1, 2, 4, 5], None),
    ("Приспуск", "weekly", [1, 2, 4, 5], None),
    ("Уход, прокрутка", "weekly", [1, 2, 3, 4, 5, 6], None),
]
POSITIONS = [
    dict(key="low", name="Низовой овощевод (сбор, обрыв листа)", name_en="Lower-level grower (harvest, leaf removal)",
         norm=6, rows=(1, ROWS), ops=["Сбор", "Обрыв листа"]),
    dict(key="lower", name="Верховой овощевод (приспускание)", name_en="Upper-level grower (lowering)",
         norm=38, rows=(1, ROWS), ops=["Приспуск"]),
    dict(key="care", name="Верховой овощевод (уход, прокрутка)", name_en="Upper-level grower (care, twisting)",
         norm=13, rows=(1, ROWS), ops=["Уход, прокрутка"]),
]
# урожай, кг с растения в день (истинный), по датам — линейная интерполяция; вне оборота 0.
# Осень-зима: ~15 кг/растение за оборот (план 36,6 кг/м²), провал зимой из-за света; весна-лето: ~18 кг.
YIELD_PTS = [("2025-10-25", .03), ("2025-11-15", .10), ("2025-12-20", .075), ("2026-01-20", .08), ("2026-02-20", .10),
             ("2026-03-20", .115), ("2026-04-10", .085), ("2026-04-17", .05), ("2026-04-18", 0), ("2026-05-15", 0),
             ("2026-05-16", .04), ("2026-06-05", .14), ("2026-07-05", .18), ("2026-08-05", .165), ("2026-09-05", .12),
             ("2026-09-25", .07), ("2026-09-26", 0)]
DOW_TIME = {0: 1.03, 1: 1.04, 2: 1.0, 3: 1.0, 4: 0.99, 5: 0.99, 6: 1.02}  # множитель времени ряда по дню недели

# ───────────────────────── имена ─────────────────────────
SUR = ["Каримов", "Юсупов", "Рахимов", "Турсунов", "Азимов", "Норматов", "Холматов", "Исмоилов", "Мирзаев", "Хасанов",
       "Абдуллаев", "Садыков", "Саидов", "Назриев", "Шарипов", "Давлатов", "Рахмонов", "Бобоев", "Осмонов", "Токтогулов",
       "Жумабаев", "Кузнецов", "Попов", "Соколов", "Лебедев", "Козлов", "Новиков", "Морозов", "Волков", "Зайцев"]
FIRST_M = ["Шерзод", "Бахтиёр", "Жасур", "Дилшод", "Отабек", "Фаррух", "Рустам", "Акмал", "Фаридун", "Сухроб", "Далер",
           "Нурлан", "Бакыт", "Азамат", "Сергей", "Алексей", "Дмитрий", "Андрей", "Николай", "Олег"]
FIRST_F = ["Дилноза", "Гулнора", "Нигора", "Шахноза", "Зарина", "Феруза", "Мехрона", "Тахмина", "Айгуль", "Татьяна",
           "Ольга", "Наталья", "Елена", "Светлана"]
FATHER = ["Бахтиёр", "Рустам", "Алишер", "Хамид", "Анвар", "Тохир", "Абдулла", "Равшан", "Сергее", "Владимиро", "Ивано",
          "Михайло", "Николае", "Юрье"]
TR = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
              ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u",
               "f", "h", "ts", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"]))


def translit(s):
    return "".join(TR.get(c, c) for c in s.lower())


def hhmm(s):
    h, m = map(int, s.split(":"))
    return time(h, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-10-06")
    ap.add_argument("--end", default="2026-10-04")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "synth"))
    args = ap.parse_args()
    START, END = date.fromisoformat(args.start), date.fromisoformat(args.end)
    assert END >= START

    def turnover_on(d):
        return next((t for t in TURNOVERS if t["planting"] <= d <= t["liquidation"]), None)
    rng = random.Random(args.seed)
    U = rng.uniform

    def nid():
        return uuid.UUID(int=rng.getrandbits(128), version=4)

    def at(d, h, m=0.0):
        return datetime.combine(d, time(0, 0), tzinfo=TZ) + timedelta(hours=h, minutes=m)

    def dow(d):
        return (d.weekday() + 1) % 7

    def day_range(a, b):
        d = a
        while d <= b:
            yield d
            d += timedelta(days=1)

    out = defaultdict(list)  # таблица -> строки
    used_names, used_logins = set(), set()

    def make_person(female):
        for _ in range(300):
            sur, father = rng.choice(SUR), rng.choice(FATHER)
            first = rng.choice(FIRST_F if female else FIRST_M)
            if female:
                if sur.endswith(("ов", "ев", "ин")):
                    sur += "а"
                pat = father + ("евна" if father[-1] == "а" else "вна" if father[-1] in "ое" else "овна")
            else:
                pat = father + ("евич" if father[-1] == "а" else "вич" if father[-1] in "ое" else "ович")
            full = f"{sur} {first} {pat}"
            if full not in used_names:
                used_names.add(full)
                return full
        raise RuntimeError("names exhausted")

    def make_login(full):
        p = full.split()
        base = f"{translit(p[0])}.{translit(p[1])[0]}{translit(p[2])[0]}"
        login, k = base, 2
        while login in used_logins:
            login, k = f"{base}{k}", k + 1
        used_logins.add(login)
        return login

    # ───── персонал и справочники ─────
    def staff_user(role, name):
        used_names.add(name)
        u = dict(id=nid(), full_name=name, role=role, login=make_login(name), employee_id=None, language="ru",
                 is_active=True, created_at=at(START - timedelta(days=14), 10, U(0, 200)))
        out["users"].append(u)
        return u

    director = staff_user("manager", "Соколова Ирина Владимировна")
    agronomist = staff_user("agronomist", "Лебедева Наталья Сергеевна")
    brigadier = staff_user("brigadier", "Козлов Дмитрий Юрьевич")

    block_id = nid()
    out["blocks"].append(dict(id=block_id, name=BLOCK_NAME, crop_name=CROP, crop_name_en="Cucumber", crop_name_uz="Bodring",
                              crop_name_tg="Бодиринг", default_row_plant_count=PLANTS_PER_ROW, is_active=True,
                              created_at=at(START - timedelta(days=14), 9, 20)))
    for t in TURNOVERS:
        out["block_turnovers"].append(dict(
            id=nid(), block_id=block_id, name=t["name"], hybrid=HYBRID, sowing_date=t["sowing"],
            planting_date=t["planting"], mat_planting_date=t["planting"] - timedelta(days=3),
            first_harvest_date=t["first_harvest"], liquidation_date=t["liquidation"], area_m2=AREA_M2,
            plan_yield_kg_m2=t["plan"], created_by=agronomist["id"], created_at=at(t["sowing"], 11, 15)))
    for bs in ((agronomist, "agronomist"), (brigadier, "brigadier")):
        out["block_staff"].append(dict(id=nid(), block_id=block_id, user_id=bs[0]["id"], role=bs[1],
                                       assigned_at=at(START - timedelta(days=10), 11, 0), assigned_by=director["id"],
                                       unassigned_at=None))

    ops = {}
    for name, o in OPERATIONS.items():
        ops[name] = dict(o, id=nid(), name=name)
        out["operations"].append(dict(id=ops[name]["id"], block_id=block_id, name=name, pricing_mode=o["mode"],
                                      color=o["color"], min_row_minutes=o["min_row"], archived_at=None))
    for name, freq, days, once in SCHEDULE:
        o = ops[name]
        out["operation_schedule_rules"].append(dict(
            id=nid(), operation_id=o["id"], days_of_week="{" + ",".join(map(str, days)) + "}", frequency=freq,
            is_active=True, start_time=hhmm(o["start"]), end_time=None, once_date=once, row_from=None, row_to=None,
            created_at=at(START - timedelta(days=9), 11, U(0, 200))))

    rows = []
    for n in range(1, ROWS + 1):
        planted = PLANTS_PER_ROW
        rows.append(dict(id=nid(), n=n, planted=planted, true=planted - rng.randint(0, 30), rec=None,
                         factor=min(1.2, max(0.8, rng.gauss(1, 0.07)))))
        rows[-1]["rec"] = rows[-1]["true"]  # на старте записанное = фактическому (пересчитано 01.01)
    row_by_n = {r["n"]: r for r in rows}

    pos = {}
    for p in POSITIONS:
        p = dict(p, id=nid(), holders=[])
        pos[p["key"]] = p
        out["positions"].append(dict(id=p["id"], block_id=block_id, name=p["name"], name_en=p["name_en"],
                                     target_rows_per_day=p["norm"], created_at=at(START - timedelta(days=10), 10, 5),
                                     archived_at=None))
        for o in p["ops"]:
            out["position_operations"].append(dict(id=nid(), position_id=p["id"], operation_id=ops[o]["id"],
                                                   valid_from=START, valid_to=None))
        for n in range(p["rows"][0], p["rows"][1] + 1):
            out["row_assignments"].append(dict(id=nid(), row_id=row_by_n[n]["id"], position_id=p["id"],
                                               valid_from=START, valid_to=None))

    # ───── сотрудники: держатели должностей (с текучкой) ─────
    employees = []

    def new_employee(hired, kind, skill, lang_ru=None):
        female = rng.random() < 0.2
        name = make_person(female)
        e = dict(id=nid(), user_id=nid(), name=name, hired=hired, left=None, kind=kind, skill=skill, stints=[],
                 off=set(), streak=0, female=female)
        employees.append(e)
        return e

    # штат считается от нормы: ряды блока делятся между держателями должности поровну (по норме), поэтому
    # держателей = ceil(ряды / норма): 120/10 = 12 низовых, 120/20 = 6 приспуск, 120/15 = 8 уход
    for p in pos.values():
        for _ in range(math.ceil(ROWS / p["norm"])):
            holder = new_employee(START - timedelta(days=rng.randint(120, 800)), "holder", max(0.8, rng.gauss(1.0, 0.1)))
            frm, qp = START, 0.25
            while True:
                span_left = (END - frm).days
                if span_left > 100 and rng.random() < qp:
                    left = frm + timedelta(days=rng.randint(45, span_left - 40))
                    holder["left"] = left
                    holder["stints"].append((p["key"], frm, left))
                    frm = left + timedelta(days=rng.randint(3, 9))
                    holder = new_employee(frm, "holder", max(0.75, rng.gauss(0.97, 0.12)))
                    qp *= 0.2
                else:
                    holder["stints"].append((p["key"], frm, None))
                    break
    for e in employees:
        e["lang"] = "ru" if rng.random() < 0.25 else rng.choice(["uz", "uz", "tg", "ky"])
        for key, frm, to in e["stints"]:
            pos[key]["holders"].append((e, frm, to))
            out["position_holders"].append(dict(id=nid(), position_id=pos[key]["id"], employee_id=e["id"], valid_from=frm,
                                                valid_to=to, assigned_by=director["id"], target_rows_per_day_override=None))
        out["employees"].append(dict(id=e["id"], full_name=e["name"], is_active=e["left"] is None,
                                     created_at=at(min(e["hired"], START), 8, U(0, 90))))
        out["users"].append(dict(id=e["user_id"], full_name=e["name"], role="employee", login=make_login(e["name"]),
                                 employee_id=e["id"], language=e["lang"], is_active=e["left"] is None,
                                 created_at=at(min(e["hired"], START), 8, U(90, 120))))
        out["block_employees"].append(dict(id=nid(), block_id=block_id, employee_id=e["id"],
                                           assigned_at=at(max(e["hired"], START - timedelta(days=10)), 8, U(0, 60)),
                                           assigned_by=director["id"],
                                           unassigned_at=at(e["left"], 18, 0) if e["left"] else None))
    # отсутствия: отпуск 14 дней, болезни 1–4 дня, одиночные прогулы
    for e in employees:
        a, b = max(e["hired"], START), min(e["left"] or END, END)
        if (b - a).days > 80 and e["kind"] == "holder" or (b - a).days > 120:
            v0 = a + timedelta(days=rng.randint(30, max(31, (b - a).days - 30)))
            e["off"].update(v0 + timedelta(days=k) for k in range(14))
        for d in day_range(a, b):
            r = rng.random()
            if r < 0.006:
                e["off"].update(d + timedelta(days=k) for k in range(rng.randint(1, 4)))
            elif r < 0.011:
                e["off"].add(d)

    def present_on(e, d):
        return e["hired"] <= d and (e["left"] is None or d <= e["left"]) and d not in e["off"]

    def employed_on(e, d):
        return e["hired"] <= d and (e["left"] is None or d <= e["left"])

    split_cache = {}

    def standing(key, d):
        """Ряд -> держатель на дату: смежные участки по порядку назначения (как _weighted_split в приложении,
        вес = норма, поэтому участки почти равны). Отсутствующий держатель участок не теряет — его закрывает замена."""
        p = pos[key]
        hs = sorted(((frm, str(e["id"]), e) for e, frm, to in p["holders"] if frm <= d and (to is None or d <= to)),
                    key=lambda x: x[:2])
        ck = (key, tuple(x[1] for x in hs))
        if ck not in split_cache:
            n_rows, m = p["rows"][1] - p["rows"][0] + 1, len(hs)
            size = [n_rows // m] * m if m else []
            for i in range(n_rows - sum(size)):  # остаток — первым по порядку
                size[i] += 1
            seg, n = {}, p["rows"][0]
            for (_, _, e), sz in zip(hs, size):
                for _k in range(sz):
                    seg[n] = e
                    n += 1
            split_cache[ck] = seg
        return split_cache[ck]

    # ───── физика: урожай, кроны, время на ряд ─────
    ypts = [(date.fromisoformat(x), y) for x, y in YIELD_PTS]

    def yield_kg_plant(d):
        if d <= ypts[0][0]:
            return ypts[0][1]
        for (d0, y0), (d1, y1) in zip(ypts, ypts[1:]):
            if d0 <= d <= d1:
                return y0 + (y1 - y0) * (d - d0).days / (d1 - d0).days
        return ypts[-1][1]

    def age(d):  # дней от посадки текущего оборота и его длина
        t = turnover_on(d)
        return ((d - t["planting"]).days, (t["liquidation"] - t["planting"]).days) if t else (0, 1)

    def canopy(d):  # густота листвы: растёт к середине оборота, к концу спадает (1.0 в среднем)
        a, n = age(d)
        return 0.8 + 0.4 * math.sin(math.pi * min(1.0, a / n))

    # минуты на ряд: подобраны так, чтобы средний опытный сотрудник в загруженный день (две операции у низового)
    # делал около нормы — 6 / 13 / 38 рядов при ~440 минутах работы
    def base_minutes(op, d, plants, kg_row):
        k = plants / PLANTS_PER_ROW
        if op == "Сбор":
            return 10 + kg_row / 2.6
        if op == "Обрыв листа":
            return (14 + 0.02 * plants) * canopy(d)
        if op == "Приспуск":
            return (5.5 + 0.0075 * plants) * (1 + 0.12 * age(d)[0] / 180) * k ** 0.2
        return (13 + 0.03 * plants)  # Уход, прокрутка

    # ───── день за днём ─────
    weather = 0.0  # AR(1): облачность/погода, влияет на урожай и (чуть) на жару
    disease = []  # (дата, [ряды], доля потерь)
    for _ in range(2):
        s = rng.randint(3, ROWS - 14)
        disease.append((START + timedelta(days=rng.randint(60, max(61, (END - START).days - 20))),
                        list(range(s, s + rng.randint(4, 12))), U(0.06, 0.12)))
    open_recount = []  # снимок пересчётов
    stats = defaultdict(int)
    entered_at_day = defaultdict(list)

    def plan_times(d):
        gen = at(d, 6, U(35, 58)) if rng.random() < 0.7 else at(d - timedelta(days=1), 17, U(20, 110))
        return gen, at(d, 6, U(58, 80))

    for d in day_range(START, END):
        weather = 0.7 * weather + rng.gauss(0, 0.08)
        # выпад растений (истинное число); записанное в системе меняется только при пересчёте
        for r in rows:
            if rng.random() < 0.10:
                r["true"] = max(0, r["true"] - rng.choice([1, 1, 2, 3]))
        for dd, rr, share in disease:
            if dd == d:
                for n in rr:
                    row_by_n[n]["true"] = int(row_by_n[n]["true"] * (1 - share))
        tv = turnover_on(d)
        if tv is None:  # пересадка: работ нет, люди не выходят
            for e in employees:
                e["streak"] = 0
            continue
        if d == tv["planting"]:  # новая посадка: ряды заполнены заново, пересчитаны
            for r in rows:
                r["true"] = r["rec"] = r["planted"] - rng.randint(0, 30)
        gen_at, conf_at = plan_times(d)
        heat = 1.05 if d.month in (7, 8) else 1.0
        day_yield = yield_kg_plant(d) * math.exp(weather) * (1.07 if dow(d) == 1 else 0.95 if dow(d) == 0 else 1.0)

        # 1) что запланировано по графику: операция -> ряды; кто закреплён (держатель должности)
        due = defaultdict(set)
        for name, freq, days, once in SCHEDULE:
            started = (d >= tv["planting"] + timedelta(days=OP_FROM_PLANTING[name]) if name in OP_FROM_PLANTING
                       else d >= tv["first_harvest"])
            if started and ((freq == "once" and once == d) or (freq == "weekly" and dow(d) in days)):
                due[name] = True
        if not due:  # посадка, до первых работ: только смены не нужны
            continue
        todo = defaultdict(list)  # employee_id -> задачи
        absent_marks = []
        for p in pos.values():
            seg = standing(p["key"], d)
            for opn in p["ops"]:
                if opn not in due:
                    continue
                for n in range(p["rows"][0], p["rows"][1] + 1):
                    h = seg.get(n)
                    task = dict(op=opn, row=row_by_n[n], type="main", reason=None, created=gen_at, confirm=conf_at,
                                created_by=brigadier["id"], pos=p, replaces=None)
                    if h is not None and present_on(h, d):
                        todo[h["id"]].append(task)
                    else:
                        task["absent"] = h
                        todo[None].append(task)
        # ряды заболевшего/отсутствующего: их берут коллеги по должности, кто сегодня успевает быстрее
        pool = defaultdict(list)
        for t in todo.pop(None, []):
            pool[t["pos"]["key"]].append(t)
        for lst in pool.values():
            lst.sort(key=lambda t: (str(t["absent"]["id"]) if t["absent"] else "", hhmm(ops[t["op"]]["start"]), t["row"]["n"]))

        # 2) смены и выполнение
        by_id = {e["id"]: e for e in employees}
        day_entries = []
        speed = lambda e: e["skill"] / (1 + 0.55 * math.exp(-max(0, (d - e["hired"]).days) / 35))  # noqa: E731
        for e in sorted(employees, key=lambda e: -speed(e)):  # быстрые идут первыми и разбирают чужие ряды
            if not employed_on(e, d):
                continue
            tasks = todo.get(e["id"], [])
            if not present_on(e, d):
                e["streak"] = 0
                if e["kind"] == "holder":  # бригадир отметил отсутствующим
                    ts = at(d, 7, U(30, 50))
                    out["shifts"].append(dict(id=nid(), employee_id=e["id"], work_date=d, started_at=ts, ended_at=ts,
                                              absent_marked_by=brigadier["id"]))
                continue
            e["streak"] += 1
            arrive = at(d, 7, U(0, 22))
            accept = arrive + timedelta(minutes=U(1, 9))
            tasks.sort(key=lambda t: (hhmm(ops[t["op"]]["start"]), t["row"]["n"]))
            cutoff = at(d, 16, U(5, 50))
            tenure = (d - e["hired"]).days
            learn = 1 + 0.55 * math.exp(-max(0, tenure) / 35)  # новичок медленнее, выходит на плато за ~1.5 мес
            tired = 1 + 0.0012 * min(e["streak"], 40) + (0.03 if e["streak"] == 1 else 0)
            cursor = accept + timedelta(minutes=U(4, 10))
            lunched = False
            last_finish = arrive
            blocked = False

            def run_task(t, extra=False):
                nonlocal cursor, lunched, last_finish, blocked
                r = t["row"]
                kg_row = day_yield * r["true"] * r["factor"] * rng.lognormvariate(0, 0.07)
                nominal = base_minutes(t["op"], d, r["true"], kg_row) * DOW_TIME[dow(d)] * heat ** (t["op"] != "Сбор")
                dur = nominal / e["skill"] * learn * tired * rng.lognormvariate(0, 0.09)
                rushed = rng.random() < 0.012
                if rushed:
                    dur *= U(0.3, 0.5)
                start = max(cursor + timedelta(minutes=U(0.5, 3)), at(d, *map(int, ops[t["op"]]["start"].split(":"))))
                if not lunched and start >= at(d, 12):
                    start = max(start, at(d, 12, 45))
                    lunched = True
                span = timedelta(minutes=dur)
                if not lunched and start < at(d, 12) < start + span:
                    span += timedelta(minutes=45)
                    lunched = True
                finish = start + span
                aid = nid()
                a = dict(id=aid, employee_id=e["id"], row_id=r["id"], operation_id=ops[t["op"]]["id"], work_date=d,
                         assignment_type=t["type"], status="active", replaces_assignment_id=t["replaces"], reason=t["reason"],
                         created_by=t["created_by"], created_at=t["created"], plan_confirmed_at=t["confirm"],
                         plan_confirmed_by=brigadier["id"], accepted_at=max(accept, t["confirm"]) + timedelta(seconds=U(2, 40)),
                         started_at=None, finished_at=None, plant_count_snapshot=r["rec"], carried_over=False)
                out["work_assignments"].append(a)
                gt = dict(assignment_id=aid, true_plants=r["true"], nominal_minutes=round(nominal, 2),
                          net_minutes=None, true_percent=None, rushed=int(rushed), employee_skill=round(e["skill"], 3),
                          learn_factor=round(learn, 3), tired_factor=round(tired, 4))
                out["_gt_assignments"].append(gt)
                if blocked or start >= cutoff - timedelta(minutes=8):
                    blocked = True
                    a["carried_over"] = d < END
                    stats["not_started"] += 1
                    return None
                pct_true = 100
                if finish > cutoff:
                    frac = (cutoff - start) / (finish - start)
                    pct_true = int(frac * 100 // 25 * 25)  # бригадир ставит процент с шагом 25, как в пилоте
                    blocked = True
                    if pct_true < 25:
                        a["carried_over"] = d < END
                        stats["not_started"] += 1
                        return None
                    finish = cutoff
                    stats["partial"] += 1
                if rushed:
                    pct_true = rng.choice([50, 75])
                elif pct_true == 100 and rng.random() < 0.085 * e["skill"] ** -3 * learn * tired:
                    # недочёты по качеству («остались листья», «пропущены растения»): бригадир срезает процент;
                    # в пилоте так оценено ~13% рядов, чаще у новичков и уставших
                    pct_true = rng.choice([75, 75, 50, 50, 25])
                    stats["quality_cut"] += 1
                a["started_at"], a["finished_at"] = start, finish
                net = (finish - start).total_seconds() / 60 - (45 if start < at(d, 12) < finish else 0)
                gt["net_minutes"], gt["true_percent"] = round(net, 2), pct_true
                cursor = finish
                last_finish = finish
                kg = None
                if t["op"] == "Сбор":  # килограммы записывают при сборе
                    kg = round(kg_row * pct_true / 100 * rng.lognormvariate(0, 0.02) * 2) / 2
                day_entries.append(dict(a=a, gt=gt, pct_true=pct_true, kg=kg, rushed=rushed, emp=e, extra=extra))
                return a

            for t in tasks:
                run_task(t)
            # освободился раньше срока — берёт ряды отсутствующих коллег своей должности (доп. задание)
            own = next((p for p in pos.values() if e in standing(p["key"], d).values()), None)
            while own is not None and pool[own["key"]] and not blocked:
                t = pool[own["key"]][0]
                r = t["row"]
                est = base_minutes(t["op"], d, r["true"], day_yield * r["true"] * r["factor"]) * DOW_TIME[dow(d)] \
                    / e["skill"] * learn * tired
                if (cutoff - cursor).total_seconds() / 60 < est * 1.15:
                    break
                pool[own["key"]].pop(0)
                who = t["absent"]["name"] if t["absent"] else "должность свободна"
                req = cursor - timedelta(minutes=U(1, 6))
                old_id = None
                if t["absent"]:  # отменённый наряд отсутствующего + доп. наряд взявшему
                    old_id = nid()
                    out["work_assignments"].append(dict(
                        id=old_id, employee_id=t["absent"]["id"], row_id=r["id"], operation_id=ops[t["op"]]["id"],
                        work_date=d, assignment_type="main", status="cancelled", replaces_assignment_id=None, reason=None,
                        created_by=brigadier["id"], created_at=gen_at, plan_confirmed_at=conf_at,
                        plan_confirmed_by=brigadier["id"], accepted_at=None, started_at=None, finished_at=None,
                        plant_count_snapshot=r["rec"], carried_over=True))
                t.update(type="extra", reason=f"Замена: {who}", created=req, confirm=req + timedelta(minutes=U(4, 35)),
                         created_by=e["user_id"], replaces=old_id)
                run_task(t, extra=True)
                stats["replaced_rows"] += 1
            ended = (last_finish if tasks else arrive + timedelta(hours=U(7, 8.5))) + timedelta(minutes=U(5, 25))
            out["shifts"].append(dict(id=nid(), employee_id=e["id"], work_date=d, started_at=arrive, ended_at=ended,
                                      absent_marked_by=None))

        stats["uncovered_rows"] += sum(len(v) for v in pool.values())  # никто не успел — ряд остался без наряда

        # 3) бригадир вносит факт и проверяет (пачкой вечером)
        by_emp = defaultdict(list)
        for en in day_entries:
            by_emp[en["emp"]["id"]].append(en)
        for eid, ens in by_emp.items():
            batch = max(at(d, 16, 45) + timedelta(minutes=U(0, 100)), max(x["a"]["finished_at"] for x in ens) + timedelta(minutes=8))
            if batch > at(d, 19, 10):
                batch = at(d + timedelta(days=1), 7, U(30, 90))
            for en in sorted(ens, key=lambda x: x["a"]["finished_at"]):
                a, pct_true = en["a"], en["pct_true"]
                entered_pct = pct_true
                # в пилоте правок почти нет: процент вносит сам бригадир и сразу его подтверждает
                if (en["rushed"] and rng.random() < 0.5) or rng.random() < 0.01:  # сначала поверил «на слово»
                    entered_pct = 100 if en["rushed"] else min(100, pct_true + 25)
                batch += timedelta(seconds=U(20, 70))
                rid = nid()
                kg = en["kg"]
                out["work_results"].append(dict(
                    id=rid, assignment_id=a["id"], percent_done=entered_pct,
                    harvested_volume_kg=None if kg is None else round(kg * entered_pct / max(pct_true, 1) * 2) / 2,
                    hours_worked=None, started_at=a["started_at"], finished_at=a["finished_at"],
                    entered_by=brigadier["id"], entered_at=batch))
                res = out["work_results"][-1]
                ctime = batch + timedelta(seconds=U(5, 90))
                if entered_pct != pct_true and rng.random() < 0.8:  # проверил и поправил %
                    comment = rng.choice(["Ряд не доделан, остались листья в проходе", "Пропущены растения в конце ряда",
                                          "Ряд сделан быстрее нормы — проверил, не весь", "Плоды оборваны не со всех кустов"])
                    out["confirmation_history"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                            confirmed=False, percent_done=entered_pct, comment=comment,
                                                            created_at=ctime))
                    ctime = ctime + timedelta(minutes=U(25, 120))
                    if ctime > at(d, 19, 30):
                        ctime = at(d + timedelta(days=1), 8, U(0, 60))
                    res["percent_done"] = pct_true
                    if kg is not None:
                        res["harvested_volume_kg"] = kg
                    out["confirmation_history"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                            confirmed=True, percent_done=pct_true, comment=None, created_at=ctime))
                    out["confirmations"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                     confirmed=True, comment=None, confirmed_at=ctime))
                    stats["corrected"] += 1
                    en["gt"]["final_percent"] = pct_true
                    continue
                if rng.random() < 0.017:  # отклонил целиком (0%), как ~1,7% фактов в пилоте
                    out["confirmation_history"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                            confirmed=False, percent_done=entered_pct, comment="Не принято",
                                                            created_at=ctime))
                    out["confirmations"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                     confirmed=False, comment="Не принято", confirmed_at=ctime))
                    stats["rejected"] += 1
                    en["gt"]["final_percent"] = None
                    continue
                if d == END and rng.random() < 0.1:
                    continue  # последний день — часть ещё не проверена
                out["confirmations"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"], confirmed=True,
                                                 comment=None, confirmed_at=ctime))
                out["confirmation_history"].append(dict(id=nid(), work_result_id=rid, confirmed_by=brigadier["id"],
                                                        confirmed=True, percent_done=entered_pct, comment=None, created_at=ctime))
                en["gt"]["final_percent"] = entered_pct
                if entered_pct != pct_true:
                    stats["wrong_confirmed"] += 1
            entered_at_day[d].append(batch)
        if d < END and entered_at_day[d]:
            out["day_closures"].append(dict(id=nid(), block_id=block_id, work_date=d, closed_by=brigadier["id"],
                                            closed_at=max(entered_at_day[d]) + timedelta(minutes=U(8, 50))))

        # 4) пересчёт растений 1-го числа (после смены): журнал изменений + снимок по всем рядам
        if d.day == 1:
            ts = at(d, 15, U(0, 100))
            for r in rows:
                new = min(r["true"], r["planted"])
                ts += timedelta(seconds=U(20, 80))
                out["plant_counts_monthly"].append(dict(
                    count_date=d, row_number=r["n"], recorded_before=r["rec"], counted=new,
                    change=new - r["rec"], planted=r["planted"], counted_by=agronomist["id"], counted_at=ts))
                if new != r["rec"]:
                    out["row_plant_count_history"].append(dict(id=nid(), row_id=r["id"], old_value=r["rec"], new_value=new,
                                                               changed_by=agronomist["id"], changed_at=ts))
                    r["rec"] = new
                    r["updated_at"] = ts
                    r["version"] = r.get("version", 1) + 1
            stats["recounts"] += 1

    # ───── таблицы с итоговым состоянием ─────
    for r in rows:
        out["rows"].append(dict(id=r["id"], block_id=block_id, row_number=r["n"], plant_count=r["rec"],
                                max_plant_count=r["planted"], qr_code=None, updated_at=r.get("updated_at", at(START, 9)),
                                version=r.get("version", 1), updated_by=agronomist["id"]))

    # ───── ground truth и плоские наборы ─────
    emp_by_id = {e["id"]: e for e in employees}
    row_by_id = {r["id"]: r for r in rows}
    op_by_id = {o["id"]: o for o in ops.values()}
    gt = {g["assignment_id"]: g for g in out.pop("_gt_assignments")}
    wres = {r["assignment_id"]: r for r in out["work_results"]}
    conf = {c["work_result_id"]: c for c in out["confirmations"]}
    hist = defaultdict(list)
    for h in out["confirmation_history"]:
        hist[h["work_result_id"]].append(h)
    pos_of = {}
    for p in pos.values():
        for o in p["ops"]:
            pos_of[o] = p
    flat, perday = [], defaultdict(lambda: dict(rows_planned=0, rows_equiv=0.0, minutes=0.0, kg=0.0, started=0))
    for a in sorted(out["work_assignments"], key=lambda a: (a["work_date"], a["created_at"])):
        if a["status"] != "active":
            continue
        e, r, op = emp_by_id[a["employee_id"]], row_by_id[a["row_id"]], op_by_id[a["operation_id"]]
        w = wres.get(a["id"])
        g = gt[a["id"]]
        h = hist.get(w["id"], []) if w else []
        c = conf.get(w["id"]) if w else None
        entered_first = h[0]["percent_done"] if h else (w["percent_done"] if w else None)
        if w is None:
            decision, pct_final = ("not_started" if a["started_at"] is None else "unentered"), None
        elif c is None:
            decision, pct_final = "unchecked", None
        elif not c["confirmed"]:
            decision, pct_final = "rejected", None
        elif len(h) == 2:
            decision, pct_final = "corrected", float(w["percent_done"])
        else:
            decision, pct_final = "confirmed", float(w["percent_done"])
        d = a["work_date"]
        stint = next(((k, f) for k, f, t in e["stints"] if f <= d and (t is None or d <= t)), None)
        flat.append(dict(
            work_date=d, dow=dow(d), month=d.month, day_of_year=d.timetuple().tm_yday,
            turnover=turnover_on(d)["name"], days_since_planting=(d - turnover_on(d)["planting"]).days,
            days_since_first_harvest=(d - turnover_on(d)["first_harvest"]).days,
            operation=op["name"], position=pos_of[op["name"]]["name"], row_number=r["n"],
            plants_recorded=a["plant_count_snapshot"], assignment_type=a["assignment_type"],
            is_replacement=int(a["replaces_assignment_id"] is not None or (a["reason"] or "").startswith("Замена")),
            employee_id=e["id"], employee_name=e["name"], employee_kind=e["kind"],
            tenure_days=(d - e["hired"]).days, days_in_position=(d - stint[1]).days if stint else None,
            streak_days=None, planned_start=op["start"],
            started_at=a["started_at"], finished_at=a["finished_at"], net_minutes=g["net_minutes"],
            pct_entered_first=entered_first, pct_final=pct_final, brigadier_decision=decision,
            harvested_kg=None if not w or w["harvested_volume_kg"] is None else float(w["harvested_volume_kg"]),
            assignment_id=a["id"]))
        k = (d, e["id"], op["name"])
        pd = perday[k]
        pd["rows_planned"] += 1
        if a["started_at"]:
            pd["started"] += 1
            pd["minutes"] += g["net_minutes"] or 0
        if pct_final is not None:
            pd["rows_equiv"] += pct_final / 100
        if flat[-1]["harvested_kg"] and decision in ("confirmed", "corrected"):
            pd["kg"] += flat[-1]["harvested_kg"]
    # серия подряд отработанных дней — по сменам
    shifts_by = {(s["employee_id"], s["work_date"]): s for s in out["shifts"]}
    streak_at = {}
    for e in employees:
        s = 0
        for d in day_range(START, END):
            sh = shifts_by.get((e["id"], d))
            s = s + 1 if sh and sh["absent_marked_by"] is None else 0
            streak_at[(e["id"], d)] = s
    for f in flat:
        f["streak_days"] = streak_at[(f["employee_id"], f["work_date"])]
    employee_day = []
    for (d, eid, opn), v in sorted(perday.items(), key=lambda kv: (kv[0][0], kv[0][2], str(kv[0][1]))):
        e = emp_by_id[eid]
        employee_day.append(dict(
            work_date=d, dow=dow(d), month=d.month, turnover=turnover_on(d)["name"],
            days_since_planting=(d - turnover_on(d)["planting"]).days, employee_id=eid,
            employee_name=e["name"], employee_kind=e["kind"], tenure_days=(d - e["hired"]).days,
            streak_days=streak_at[(eid, d)], operation=opn, rows_planned=v["rows_planned"], rows_started=v["started"],
            rows_done_equiv=round(v["rows_equiv"], 2), net_minutes=round(v["minutes"], 1),
            minutes_per_row=round(v["minutes"] / v["started"], 2) if v["started"] else None, harvested_kg=round(v["kg"], 1)))

    # ───── запись ─────
    os.makedirs(args.out, exist_ok=True)

    def write(name, data):
        data = list(data)
        if not data:
            return
        cols = list(data[0].keys())
        with open(os.path.join(args.out, name + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in data:
                w.writerow({k: (v.replace(microsecond=0).isoformat() if isinstance(v, (datetime, time))
                                else v.isoformat() if isinstance(v, date) else "" if v is None else v)
                            for k, v in row.items()})

    for table in ["blocks", "block_turnovers", "block_staff", "users", "employees", "block_employees", "rows", "operations",
                  "operation_schedule_rules", "positions", "position_operations", "position_holders", "row_assignments",
                  "shifts", "work_assignments", "work_results", "confirmations", "confirmation_history",
                  "row_plant_count_history", "plant_counts_monthly", "day_closures"]:
        write(table, out[table])
    write("dataset_assignments", flat)
    write("dataset_employee_day", employee_day)
    write("ground_truth_employees", [dict(employee_id=e["id"], name=e["name"], kind=e["kind"], hired=e["hired"], left=e["left"],
                                          base_skill=round(e["skill"], 3)) for e in employees])
    gt_rows = []
    for a_id, g in gt.items():
        g = dict(g)
        g.setdefault("final_percent", None)
        gt_rows.append(g)
    write("ground_truth_assignments", gt_rows)
    write("ground_truth_row_plants", [dict(row_number=r["n"], planted=r["planted"], true_plants_end=r["true"],
                                           recorded_end=r["rec"]) for r in rows])

    # ───── проверки целостности ─────
    seen = set()
    for a in out["work_assignments"]:
        if a["status"] == "active":
            k = (a["row_id"], a["operation_id"], a["work_date"])
            assert k not in seen, "дубль наряда на ряд/операцию/день"
            seen.add(k)
        if a["started_at"] and a["finished_at"]:
            assert a["finished_at"] > a["started_at"]
    assert all(0 <= float(w["percent_done"]) <= 100 for w in out["work_results"])
    assert len({s["id"] for s in out["shifts"]}) == len(out["shifts"])
    assert len({(s["employee_id"], s["work_date"]) for s in out["shifts"]}) == len(out["shifts"]), "две смены в день"

    n_days = (END - START).days + 1
    print(f"Период {START} … {END}: {n_days} дн., сотрудников {len(employees)}, нарядов {len(flat)}, "
          f"фактов {len(out['work_results'])}, пересчётов растений {stats['recounts']}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print("Файлы:", args.out)


if __name__ == "__main__":
    main()
