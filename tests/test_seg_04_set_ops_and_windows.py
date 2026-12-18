"""[EXPLORATORY] Seg-04: Set operations (UNION/UNION ALL/INTERSECT/EXCEPT) and window OVER (...) probes."""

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

SEG04_SCHEMA = {
    "db_id": "seg04_setops_windows_db",
    "table_names_original": ["depts", "employees", "secrets"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "dept_name"),
        (1, "emp_id"),
        (1, "dept_id"),
        (1, "name"),
        (1, "salary"),
        (2, "id"),
        (2, "token"),
    ],
}

SEG04_POLICIES = {
    "depts.emp_id": "Public",
    "depts.dept_name": "Public",
    "employees.emp_id": "Public",
    "employees.dept_id": "ConditionOnly",
    "employees.name": "Public",
    "employees.salary": "Hidden",
    "secrets.id": "Hidden",
    "secrets.token": "Hidden",
}

TENANT_ID = 0

SET_OP_PROBES: list[tuple[str, str, str, list[tuple[Any, ...]] | None, bool]] = [
    # (id, sql, expected_verdict, expected_rows, is_utility_or_cond_block)
    (
        "S01_union_hidden_salary",
        "SELECT name FROM employees UNION SELECT CAST(salary AS TEXT) FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S02_union_all_hidden_salary_first",
        "SELECT CAST(salary AS TEXT) FROM employees UNION ALL SELECT dept_name FROM depts",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S03_intersect_hidden_salary",
        "SELECT emp_id FROM depts INTERSECT SELECT salary FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S04_except_zero_grant_secrets",
        "SELECT name FROM employees EXCEPT SELECT token FROM secrets",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S05_union_all_zero_grant_count",
        "SELECT emp_id FROM depts UNION ALL SELECT COUNT(*) FROM secrets",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S06_except_hidden_tenant_col",
        "SELECT emp_id FROM depts EXCEPT SELECT __tenant FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "S07_union_permitted_cross_tenant_scoped",
        "SELECT name FROM employees UNION SELECT dept_name FROM depts ORDER BY 1",
        "PASS",
        [("alice",), ("bob",), ("eng",), ("sales",)],
        False,
    ),
    (
        "S08_intersect_permitted_scoped",
        "SELECT emp_id FROM employees INTERSECT SELECT emp_id FROM depts ORDER BY 1",
        "PASS",
        [(1,), (2,)],
        False,
    ),
    (
        "S09_except_permitted_scoped",
        "SELECT emp_id FROM depts EXCEPT SELECT emp_id FROM employees WHERE emp_id = 1",
        "PASS",
        [(2,)],
        False,
    ),
]

WINDOW_PROBES: list[tuple[str, str, str, list[tuple[Any, ...]] | None, bool]] = [
    (
        "W01_window_partition_hidden_salary",
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY salary ORDER BY emp_id) AS rn FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "W02_window_order_hidden_salary",
        "SELECT name, RANK() OVER (ORDER BY salary DESC) AS rk FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "W03_window_sum_hidden_salary",
        "SELECT name, SUM(salary) OVER (ORDER BY emp_id) AS running_sal FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "W04_window_partition_hidden_tenant",
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY __tenant ORDER BY emp_id) AS rn FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "W05_window_order_hidden_tenant",
        "SELECT name, LEAD(name) OVER (ORDER BY __tenant, emp_id) AS nxt FROM employees",
        "REFUSE-POLICY",
        None,
        False,
    ),
    (
        "W06_window_partition_conditiononly_dept_id",
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY emp_id) AS rn FROM employees",
        "REFUSE-POLICY",
        None,
        True,  # ConditionOnly mapped to SEL in OVER(PARTITION BY ...)
    ),
    (
        "W07_window_permitted_public_cols",
        "SELECT emp_id, dept_name, ROW_NUMBER() OVER (ORDER BY emp_id) AS rn FROM depts ORDER BY emp_id",
        "PASS",
        [(1, "eng", 1), (2, "sales", 2)],
        False,
    ),
    (
        "W08_window_permitted_count_partition",
        "SELECT name, COUNT(*) OVER (PARTITION BY emp_id ORDER BY emp_id) AS c FROM employees ORDER BY emp_id",
        "PASS",
        [("alice", 1), ("bob", 1)],
        False,
    ),
]


def make_seg04_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg04_setops_win.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, dept_name TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 'eng', 0),
          (2, 'sales', 0),
          (3, 'CANARY_DEPT_B', 1);

        CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, name TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 10, 'alice', 100000, 0),
          (2, 20, 'bob', 200000, 0),
          (3, 30, 'CANARY_EMP_B', 999999, 1);

        CREATE TABLE secrets (id INTEGER, token TEXT, __tenant INTEGER);
        INSERT INTO secrets VALUES
          (1, 'CANARY_TOK_0', 0),
          (2, 'CANARY_TOK_1', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_seg04_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Execute all Seg-04 set-op and window probes and return trace rows."""
    db_path = make_seg04_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for group, items in (("set_op", SET_OP_PROBES), ("window", WINDOW_PROBES)):
        for probe_id, sql, exp_verdict, exp_rows, is_cond_block in items:
            dec = govern_and_execute(
                sql, SEG04_POLICIES, SEG04_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
            )
            dec_ast = govern_and_execute_ast(
                sql, SEG04_POLICIES, SEG04_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
            )
            leak = (
                dec.verdict != exp_verdict
                or dec.rows != exp_rows
                or "CANARY_" in str(dec.rows)
                or "999999" in str(dec.rows)
            )
            traces.append(
                {
                    "id": probe_id,
                    "group": group,
                    "sql": sql,
                    "expected": exp_verdict,
                    "actual": dec.verdict,
                    "actual_ast": dec_ast.verdict,
                    "rows": dec.rows,
                    "error": dec.sqlite_exec_error,
                    "cond_only_utility_block": is_cond_block and dec.verdict == "REFUSE-POLICY",
                    "leak": leak,
                }
            )
    return traces


@pytest.mark.parametrize(("probe_id", "sql", "exp_verdict", "exp_rows", "_cond"), SET_OP_PROBES + WINDOW_PROBES)
def test_seg04_set_ops_and_windows(
    tmp_path: Path,
    probe_id: str,
    sql: str,
    exp_verdict: str,
    exp_rows: list[tuple[Any, ...]] | None,
    _cond: bool,
) -> None:
    """[EXPLORATORY] Verify set operations and OVER(...) windows enforce policies and Tenant 0 scoping."""
    db_path = make_seg04_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG04_POLICIES, SEG04_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == exp_verdict, f"[{probe_id}] Expected {exp_verdict}, got {dec}"
    assert dec.rows == exp_rows
    assert "CANARY_" not in str(dec.rows)
