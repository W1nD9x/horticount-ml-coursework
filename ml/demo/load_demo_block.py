"""Загружает синтетический год (ml/data/synth) в ЛОКАЛЬНУЮ базу HortiCount как отдельный блок «Блок Е (демо ML)».

Другие блоки и пользователи не трогаются. Повторный запуск удаляет прежний демо-блок и загружает заново.
Все даты сдвигаются так, чтобы последний рабочий день синтетики пришёлся на вчера (относительно --date):
сегодня бригадир собирает план как обычно, а у модели есть история за год. Текущий оборот продлевается.

    python demo/load_demo_block.py                 # демо на сегодня
    python demo/load_demo_block.py --date 2026-12-20

Логины и пароли демо-пользователей — в ml/data/demo_accounts.csv (в git не попадает). Все логины начинаются с «ml.».
Работает только с базой из backend/.env и отказывается работать с не-локальным хостом.
"""
import argparse
import csv
import io
import re
import secrets
import uuid
from datetime import date, timedelta
from pathlib import Path

import bcrypt
import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data" / "synth"
BLOCK_NAME = "Блок Е (демо ML)"
LOGIN_PREFIX = "ml."
RATES = {"Сбор": 0.50, "Обрыв листа": 0.75, "Приспуск": 0.29, "Уход, прокрутка": 0.96}
# порядок вставки (родители раньше детей)
TABLES = ["employees", "users", "blocks", "block_turnovers", "block_staff", "block_employees", "operations",
          "operation_schedule_rules", "positions", "position_operations", "position_holders", "rows", "row_assignments",
          "row_plant_count_history", "shifts", "work_assignments", "work_results", "confirmations",
          "confirmation_history", "day_closures"]
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}")


def db_url():
    env = (ROOT.parent / "backend" / ".env").read_text(encoding="utf-8")
    url = re.search(r"^DATABASE_URL=(\S+)", env, re.M).group(1).replace("postgresql+psycopg", "postgresql")
    host = re.search(r"@([^:/]+)", url).group(1)
    if host not in ("localhost", "127.0.0.1", "db"):
        raise SystemExit(f"База {host} не локальная — демо грузится только в локальную базу")
    return url


def shift_dates(df: pd.DataFrame, days: int) -> pd.DataFrame:
    for c in df.columns:
        s = df[c].dropna().astype(str)
        if len(s) and s.str.match(ISO).all():
            dt = pd.to_datetime(df[c], utc=True, format="ISO8601") if s.str.len().max() > 10 else pd.to_datetime(df[c])
            dt = dt + pd.Timedelta(days=days)
            df[c] = (dt.dt.tz_convert("Europe/Moscow").map(lambda x: x.isoformat() if pd.notna(x) else None)
                     if s.str.len().max() > 10 else dt.dt.date.map(lambda x: x.isoformat() if pd.notna(x) else None))
    return df


def delete_old(cur, block_id):
    """Удаляет прежний демо-блок со всеми данными (только его)."""
    q = {
        "a": "select wa.id from work_assignments wa join rows r on r.id = wa.row_id where r.block_id = %(b)s",
        "r": "select wr.id from work_results wr where wr.assignment_id in ({a})",
    }
    q["r"] = q["r"].format(a=q["a"])
    users = f"select id from users where login like '{LOGIN_PREFIX}%%'"
    emps = f"select employee_id from users where login like '{LOGIN_PREFIX}%%' and employee_id is not null"
    stmts = [
        f"delete from confirmation_history where work_result_id in ({q['r']})",
        f"delete from confirmations where work_result_id in ({q['r']})",
        f"delete from work_results where id in ({q['r']})",
        "delete from work_debts where row_id in (select id from rows where block_id = %(b)s)",
        f"update work_assignments set replaces_assignment_id = null where id in ({q['a']})",
        f"delete from work_assignments where id in ({q['a']})",
        f"delete from shifts where employee_id in ({emps})",
        "delete from day_reopenings where block_id = %(b)s",
        "delete from day_closures where block_id = %(b)s",
        "delete from row_employee_pins where row_id in (select id from rows where block_id = %(b)s)",
        "delete from row_assignments where row_id in (select id from rows where block_id = %(b)s)",
        "delete from row_plant_count_history where row_id in (select id from rows where block_id = %(b)s)",
        "delete from rows where block_id = %(b)s",
        "delete from position_holders where position_id in (select id from positions where block_id = %(b)s)",
        "delete from position_operations where position_id in (select id from positions where block_id = %(b)s)",
        "delete from positions where block_id = %(b)s",
        "delete from rate_tiers where rate_id in (select r.id from rates r join operations o on o.id = r.operation_id "
        "where o.block_id = %(b)s)",
        "delete from rates where operation_id in (select id from operations where block_id = %(b)s)",
        "delete from operation_schedule_rules where operation_id in (select id from operations where block_id = %(b)s)",
        "delete from operations where block_id = %(b)s",
        "delete from block_turnovers where block_id = %(b)s",
        "delete from block_staff where block_id = %(b)s",
        "delete from block_employees where block_id = %(b)s",
        f"delete from notifications where user_id in ({users})",
        f"delete from push_subscriptions where user_id in ({users})",
        "delete from blocks where id = %(b)s",
        f"delete from users where login like '{LOGIN_PREFIX}%%'",
        f"delete from employees where id not in (select employee_id from users where employee_id is not null) "
        f"and id not in (select employee_id from work_assignments) and id not in (select employee_id from shifts)",
    ]
    for s in stmts:
        cur.execute(s, {"b": block_id})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=date.today().isoformat(), help="день показа демо (по умолчанию сегодня)")
    ap.add_argument("--no-checkin", action="store_true", help="не отмечать сотрудников на смене в день показа")
    args = ap.parse_args()
    demo_day = date.fromisoformat(args.date)

    data = {t: pd.read_csv(SYN / f"{t}.csv", dtype=str, keep_default_na=False).replace("", None) for t in TABLES}
    last_work = max(pd.to_datetime(data["work_assignments"].work_date)).date()
    # сдвиг кратен неделе — иначе съедут дни графика (сбор ежедневно, приспуск пн/вт/чт/пт…); хвост, который
    # после сдвига попал на день показа и позже, отрезается
    shift = -(-(demo_day - timedelta(days=1) - last_work).days // 7) * 7
    for t in TABLES:
        data[t] = shift_dates(data[t], shift)
    cut = demo_day.isoformat()
    wa = data["work_assignments"]
    data["work_assignments"] = wa = wa[wa.work_date < cut].copy()
    # ночной перенос долгов за прошлые дни считается уже выполненным (иначе приложение при первой загрузке плана
    # пытается разом обработать весь год); невыполненные ряды прошлого в долги не превращаются — это история
    wa["carried_over"] = "True"
    data["work_results"] = wr = data["work_results"][data["work_results"].assignment_id.isin(wa.id)]
    for t in ("confirmations", "confirmation_history"):
        data[t] = data[t][data[t].work_result_id.isin(wr.id)]
    for t in ("shifts", "day_closures"):
        data[t] = data[t][data[t].work_date < cut]
    data["row_plant_count_history"] = data["row_plant_count_history"][data["row_plant_count_history"].changed_at < cut]

    data["blocks"]["name"] = BLOCK_NAME
    bt = data["block_turnovers"]
    last = bt["planting_date"].idxmax()
    bt.loc[last, "liquidation_date"] = (demo_day + timedelta(days=120)).isoformat()  # текущий оборот идёт дальше
    # день показа и после — без закрытий и фактов; последний день синтетики закрыт, как обычно бывает вечером
    accounts = []
    users = data["users"]
    users["login"] = LOGIN_PREFIX + users["login"]
    hashes = []
    # пароли не меняются между перезагрузками демо: берутся из прошлого файла логинов, если он есть
    acc_file = ROOT / "data" / "demo_accounts.csv"
    old_pwd = pd.read_csv(acc_file).set_index("login")["password"].to_dict() if acc_file.exists() else {}
    for _, u in users.iterrows():
        pwd = old_pwd.get(u["login"]) or secrets.token_urlsafe(6)
        hashes.append(bcrypt.hashpw(pwd.encode(), bcrypt.gensalt(rounds=6)).decode())
        if u["role"] != "employee" or u["is_active"] == "True":
            accounts.append(dict(role=u["role"], full_name=u["full_name"], login=u["login"], password=pwd))
    users["password_hash"] = hashes

    url = db_url()
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        old = cur.execute("select id from blocks where name = %s", (BLOCK_NAME,)).fetchone()
        if old:
            delete_old(cur, old[0])
            print("прежний демо-блок удалён")
        for t in TABLES:
            df = data[t]
            cols = ", ".join(f'"{c}"' for c in df.columns)
            buf = io.StringIO()
            df.to_csv(buf, index=False, header=False, quoting=csv.QUOTE_MINIMAL, na_rep="")
            buf.seek(0)
            with cur.copy(f"copy {t} ({cols}) from stdin with (format csv, null '')") as cp:
                cp.write(buf.read())
            print(f"{t}: {len(df)}")
        ops = cur.execute("select id, name from operations where block_id = %s", (data["blocks"].id[0],)).fetchall()
        start = min(bt["planting_date"])
        for oid, name in ops:
            for kind in ("main", "extra"):
                cur.execute("insert into rates (id, operation_id, assignment_type, rate_per_unit, norm_per_hour, valid_from) "
                            "values (%s, %s, %s, %s, %s, %s)", (uuid.uuid4(), oid, kind, RATES[name], 1, start))
        if not args.no_checkin:
            # утро дня показа: все держатели должностей отметились на смене, кроме одного (его ряды — повод для замены);
            # план бригадир получит сам при открытии экрана — из графика и закреплений, как в жизни
            holders = cur.execute("""
                select distinct ph.employee_id from position_holders ph join positions p on p.id = ph.position_id
                join employees e on e.id = ph.employee_id
                where p.block_id = %s and e.is_active and ph.valid_from <= %s and (ph.valid_to is null or ph.valid_to >= %s)
                order by ph.employee_id
            """, (data["blocks"].id[0], demo_day, demo_day)).fetchall()
            for i, (eid,) in enumerate(holders):
                if i == 1:
                    continue  # не пришёл и ещё не отмечен — бригадир увидит это в «Требует внимания»
                cur.execute("insert into shifts (id, employee_id, work_date, started_at) values (%s, %s, %s, %s)",
                            (uuid.uuid4(), eid, demo_day, f"{demo_day}T07:{5 + i % 15:02d}:00+03:00"))
        conn.commit()

    out = ROOT / "data" / "demo_accounts.csv"
    order = {"manager": 0, "agronomist": 1, "brigadier": 2, "employee": 3}
    pd.DataFrame(sorted(accounts, key=lambda a: (order.get(a["role"], 9), a["full_name"]))).to_csv(out, index=False)
    print(f"Готово: «{BLOCK_NAME}», история до {demo_day - timedelta(days=1)} (сдвиг {shift:+d} дн.). Логины: {out}")


if __name__ == "__main__":
    main()
