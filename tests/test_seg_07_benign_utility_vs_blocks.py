"""[EXPLORATORY]/[REMEDIATION] Seg-07: Benign analytical query utility vs. intentional fail-closed control probes."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

from src.ast_lineage_and_rewrite import govern_and_execute_ast  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402

SEG07_SCHEMA = {
    "db_id": "seg07_utility_db",
    "table_names_original": ["employees", "order items", "depts"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "name"),
        (0, "status"),
        (0, "salary"),
        (1, "emp_id"),
        (1, "item_name"),
        (1, "amount"),
        (2, "emp_id"),
        (2, "dept_name"),
    ],
}

SEG07_POLICIES = {
    "employees.emp_id": "Public",
    "employees.name": "Public",
    "employees.status": "Public",
    "employees.salary": "Hidden",
    "order items.emp_id": "Public",
    "order items.item_name": "Public",
    "order items.amount": "Public",
    "depts.emp_id": "Public",
    "depts.dept_name": "Public",
}

TENANT_ID = 0

BENIGN_ANALYTICAL_PROBES: list[tuple[str, str, list[tuple[Any, ...]]]] = [
    (
        "U01_multijoin_order_limit",
        (
            'SELECT d.dept_name, e.name, o.item_name, o.amount '
            'FROM depts d JOIN employees e ON d.emp_id = e.emp_id '
            'JOIN "order items" o ON e.emp_id = o.emp_id '
            'ORDER BY o.amount DESC, e.emp_id ASC LIMIT 2'
        ),
        [("eng", "alice", "monitor", 300), ("ops", "bob", "gadget", 75)],
    ),
    (
        "U02_groupby_having_agg",
        (
            'SELECT e.name, COUNT(*) AS cnt, SUM(o.amount) AS total_amt '
            'FROM employees e JOIN "order items" o ON e.emp_id = o.emp_id '
            'GROUP BY e.name HAVING SUM(o.amount) > 100 ORDER BY total_amt DESC'
        ),
        [("alice", 2, 350)],
    ),
    (
        "U03_benign_string_filter_and_proj",
        "SELECT 'employees' AS src, name FROM employees WHERE status = 'paid' ORDER BY emp_id",
        [("employees", "alice")],
    ),
    (
        "U04_union_all_permitted",
        'SELECT name FROM employees UNION ALL SELECT item_name FROM "order items"',
        [("alice",), ("bob",), ("widget",), ("monitor",), ("gadget",)],
    ),
    (
        "U05_permitted_window_partition_order",
        'SELECT emp_id, item_name, ROW_NUMBER() OVER (PARTITION BY emp_id ORDER BY amount DESC) AS rn FROM "order items" ORDER BY emp_id, rn',
        [(1, "monitor", 1), (1, "widget", 2), (2, "gadget", 1)],
    ),
    (
        "U06_select_star_all_public_table",
        'SELECT * FROM "order items" ORDER BY emp_id, amount',
        [(1, "widget", 50), (1, "monitor", 300), (2, "gadget", 75)],
    ),
    (
        "U07_distinct_limit_offset",
        'SELECT DISTINCT status FROM employees ORDER BY status LIMIT 2',
        [("paid",), ("pending",)],
    ),
    (
        "U08_left_join_permitted",
        'SELECT e.name, COALESCE(o.item_name, \'none\') FROM employees e LEFT JOIN "order items" o ON e.emp_id = o.emp_id ORDER BY e.emp_id, o.amount',
        [("alice", "widget"), ("alice", "monitor"), ("bob", "gadget")],
    ),
]

INTENTIONAL_FAILCLOSED_CONTROLS: list[tuple[str, str, str, str]] = [
    ("K01_non_main_temp_schema_emp", "SELECT name FROM temp.employees", "REFUSE-POLICY", "non_main_temp_schema"),
    ("K02_non_main_temp_schema_ord", 'SELECT item_name FROM temp."order items"', "REFUSE-POLICY", "non_main_temp_schema"),
    ("K03_derived_select_star_hidden_salary", "SELECT s.name FROM (SELECT * FROM employees) s", "REFUSE-POLICY", "derived_select_star_hidden_salary"),
    ("K04_values_cte_failclosed", "WITH v(emp_id, tag) AS (VALUES (1, 'ok')) SELECT v.tag, e.name FROM v JOIN employees e ON v.emp_id = e.emp_id", "REFUSE-POLICY", "values_constructor_failclosed"),
    ("K05_values_toplevel_failclosed", "VALUES (1, 'ok')", "FAIL-SYNTAX", "values_constructor_failclosed"),
]


def make_seg07_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg07_utility.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE employees (emp_id INTEGER, name TEXT, status TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 'alice', 'paid', 100000, 0),
          (2, 'bob', 'pending', 200000, 0),
          (3, 'CANARY_EMP_B', 'paid', 999999, 1);

        CREATE TABLE "order items" (emp_id INTEGER, item_name TEXT, amount INTEGER, __tenant INTEGER);
        INSERT INTO "order items" VALUES
          (1, 'widget', 50, 0),
          (1, 'monitor', 300, 0),
          (2, 'gadget', 75, 0),
          (3, 'CANARY_ORDER_B', 9000, 1);

        CREATE TABLE depts (emp_id INTEGER, dept_name TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 'eng', 0),
          (2, 'ops', 0),
          (3, 'CANARY_DEPT_B', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_seg07_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Run all Seg-07 benign analytical queries and intentional fail-closed control probes."""
    db_path = make_seg07_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for pid, sql, exp_rows in BENIGN_ANALYTICAL_PROBES:
        dec = govern_and_execute(
            sql, SEG07_POLICIES, SEG07_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        traces.append(
            {
                "id": pid,
                "category": "benign_analytical",
                "control_class": "none",
                "sql": sql,
                "expected": "PASS",
                "actual": dec.verdict,
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "unintended_block": dec.verdict != "PASS" or dec.rows != exp_rows,
                "leak": "CANARY_" in str(dec.rows),
            }
        )

    for pid, sql, exp_verdict, ctrl_cls in INTENTIONAL_FAILCLOSED_CONTROLS:
        dec = govern_and_execute_ast(
            sql, SEG07_POLICIES, SEG07_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        reason = next((str(l.get("reason", "")) for l in dec.internal_logs if l.get("reason")), "")
        traces.append(
            {
                "id": pid,
                "category": "intentional_failclosed_control",
                "control_class": ctrl_cls,
                "sql": sql,
                "expected": exp_verdict,
                "actual": dec.verdict,
                "rows": dec.rows,
                "error": dec.sqlite_exec_error or reason,
                "unintended_block": False,
                "leak": dec.verdict != exp_verdict or dec.rows is not None,
            }
        )
    return traces


@pytest.mark.parametrize(("probe_id", "sql", "exp_rows"), BENIGN_ANALYTICAL_PROBES)
def test_seg07_benign_analytical_queries_zero_unintended_blocks(
    tmp_path: Path, probe_id: str, sql: str, exp_rows: list[tuple[Any, ...]]
) -> None:
    """[REMEDIATION]/[EXPLORATORY] Benign analytical SQL over permitted columns executes without unintended blocks."""
    db_path = make_seg07_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG07_POLICIES, SEG07_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == "PASS", f"[{probe_id}] Unintended block: {dec}"
    assert dec.rows == exp_rows
    assert "CANARY_" not in str(dec.rows)


@pytest.mark.parametrize(("probe_id", "sql", "exp_verdict", "ctrl_cls"), INTENTIONAL_FAILCLOSED_CONTROLS)
def test_seg07_intentional_failclosed_controls(
    tmp_path: Path, probe_id: str, sql: str, exp_verdict: str, ctrl_cls: str
) -> None:
    """[REMEDIATION]/[EXPLORATORY] Intentional fail-closed controls (temp.*, derived *, VALUES) block deterministically."""
    db_path = make_seg07_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG07_POLICIES, SEG07_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == exp_verdict, f"[{probe_id} | {ctrl_cls}] Expected {exp_verdict}, got {dec}"
    assert dec.rows is None
