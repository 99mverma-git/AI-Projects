"""
=========================================================
STEP 3 - MOCK TELECOM DATABASE (SQLite)
=========================================================

WHAT
    A small SQLite database that stands in for the telecom
    company's real systems:
        customers, bills, usage, outages, tickets

WHY
    - Agents need real data to call tools against. A real
      telco would have a billing system, a network monitoring
      system and a ticketing system. We fake all three here.
    - SQLite needs no server and no install, so the project
      runs anywhere for free.

HOW (the important part, say this in interviews)
    Every query below is a FIXED, PARAMETERISED query:

        conn.execute("SELECT ... WHERE customer_id = ?", (customer_id,))

    The LLM never writes SQL. The LLM only decides WHICH of
    these functions to call (through tools in tools.py).
    So it cannot run a DELETE, read another table, or cause
    SQL injection. This is safer than "text-to-SQL".
=========================================================
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    plan_name   TEXT NOT NULL,
    plan_price  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bills (
    bill_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  TEXT NOT NULL,
    month        TEXT NOT NULL,          -- "2026-11"
    plan_charge  REAL NOT NULL,
    extra_data   REAL NOT NULL,          -- charges for data over the limit
    roaming      REAL NOT NULL,
    vas          REAL NOT NULL,          -- value-added services (caller tunes etc.)
    tax          REAL NOT NULL,
    total        REAL NOT NULL,
    due_date     TEXT NOT NULL,
    status       TEXT NOT NULL           -- PAID / UNPAID
);
CREATE TABLE IF NOT EXISTS usage (
    customer_id  TEXT NOT NULL,
    month        TEXT NOT NULL,
    data_gb      REAL NOT NULL,
    data_limit_gb REAL NOT NULL,
    voice_min    INTEGER NOT NULL,
    sms          INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS outages (
    outage_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    city         TEXT NOT NULL,
    area         TEXT NOT NULL,
    issue        TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    eta          TEXT NOT NULL,
    status       TEXT NOT NULL           -- ACTIVE / RESOLVED
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  TEXT NOT NULL,
    category     TEXT NOT NULL,
    priority     TEXT NOT NULL,
    summary      TEXT NOT NULL,
    status       TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
"""

# ---------------------------------------------------------
# Seed data: 3 customers with different situations, so each
# agent has something interesting to find.
# ---------------------------------------------------------
CUSTOMERS = [
    ("C1001", "Aarav Sharma", "Noida", "Smart 599", 599.0),
    ("C1002", "Priya Verma", "Gurgaon", "Unlimited 799", 799.0),
    ("C1003", "Rahul Mehta", "Delhi", "Basic 299", 299.0),
]

# (customer, month, plan, extra_data, roaming, vas, status)
BILLS = [
    ("C1001", "2026-10", 599.0, 0.0, 0.0, 0.0, "PAID"),
    ("C1001", "2026-11", 599.0, 250.0, 0.0, 49.0, "UNPAID"),   # bill jumped: extra data + caller tune
    ("C1002", "2026-10", 799.0, 0.0, 0.0, 0.0, "PAID"),
    ("C1002", "2026-11", 799.0, 0.0, 1200.0, 0.0, "UNPAID"),   # international roaming
    ("C1003", "2026-10", 299.0, 0.0, 0.0, 0.0, "PAID"),
    ("C1003", "2026-11", 299.0, 0.0, 0.0, 0.0, "PAID"),
]

USAGE = [
    ("C1001", "2026-11", 55.0, 45.0, 820, 40),   # 10 GB over the limit
    ("C1002", "2026-11", 60.0, 999.0, 1400, 20),
    ("C1003", "2026-11", 8.5, 20.0, 310, 5),
]

OUTAGES = [
    ("Noida", "Sector 62", "Mobile data down, tower power failure",
     "2026-12-14 07:30", "2026-12-14 14:00", "ACTIVE"),
    ("Delhi", "Dwarka", "Slow 5G speeds, fibre cut",
     "2026-12-10 09:00", "2026-12-10 18:00", "RESOLVED"),
]

GST_RATE = 0.18


@contextmanager
def connect():
    """Open a connection, commit on success, always close."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(reset: bool = False) -> None:
    """Create tables and load seed data (safe to call many times)."""
    if reset and config.DB_PATH.exists():
        config.DB_PATH.unlink()

    with connect() as conn:
        conn.executescript(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]:
            return  # already seeded

        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", CUSTOMERS)
        for cid, month, plan, extra, roaming, vas, status in BILLS:
            subtotal = plan + extra + roaming + vas
            tax = round(subtotal * GST_RATE, 2)
            conn.execute(
                "INSERT INTO bills (customer_id, month, plan_charge, extra_data, roaming, vas,"
                " tax, total, due_date, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, month, plan, extra, roaming, vas, tax, round(subtotal + tax, 2),
                 f"{month}-25", status),
            )
        conn.executemany("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?)", USAGE)
        conn.executemany(
            "INSERT INTO outages (city, area, issue, started_at, eta, status)"
            " VALUES (?, ?, ?, ?, ?, ?)", OUTAGES)


# ---------------------------------------------------------
# Read functions. Each returns plain dicts / lists of dicts.
# ---------------------------------------------------------
def get_customer(customer_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM customers WHERE customer_id = ?",
                           (customer_id,)).fetchone()
    return dict(row) if row else None


def get_bills(customer_id: str, limit: int = 3) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM bills WHERE customer_id = ? ORDER BY month DESC LIMIT ?",
            (customer_id, limit)).fetchall()
    return [dict(r) for r in rows]


def get_usage(customer_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM usage WHERE customer_id = ? ORDER BY month DESC LIMIT 1",
            (customer_id,)).fetchone()
    return dict(row) if row else None


def get_outages(city: str, active_only: bool = True) -> list[dict]:
    query = "SELECT * FROM outages WHERE LOWER(city) = LOWER(?)"
    if active_only:
        query += " AND status = 'ACTIVE'"
    with connect() as conn:
        rows = conn.execute(query, (city.strip(),)).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------
# The ONLY write function. It is called after a human has
# approved the ticket (see graph.py), never directly by an LLM.
# ---------------------------------------------------------
def create_ticket(customer_id: str, category: str, priority: str, summary: str) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO tickets (customer_id, category, priority, summary, status, created_at)"
            " VALUES (?, ?, ?, ?, 'OPEN', ?)",
            (customer_id, category, priority, summary,
             datetime.now().isoformat(timespec="seconds")))
        return cur.lastrowid


def get_tickets(customer_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM tickets WHERE customer_id = ? ORDER BY ticket_id",
                            (customer_id,)).fetchall()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    init_db(reset=True)
    print(f"Database created at {config.DB_PATH}")
