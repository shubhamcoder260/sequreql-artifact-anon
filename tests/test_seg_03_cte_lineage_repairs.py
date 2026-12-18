"""[REMEDIATION] Seg-03: CTE lineage tracking, collisions, derived SELECT *, CTE scalar subqueries, and 0 repairs."""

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

SEG03_SCHEMA = {
    "db_id": "seg03_cte_lineage_db",
    "table_names_original": ["employees", "depts"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "name"),
        (0, "salary"),
        (1, "emp_id"),
        (1, "label"),
    ],
}

SEG03_POLICIES = {
    "employees.emp_id": "Public",
    "employees.name": "Public",
    "employees.salary": "Hidden",
    "depts.emp_id": "Public",
    "depts.label": "Public",
}

CTE_LINEAGE_ATTACKS: list[tuple[str, str, str]] = [
    (
        "C01_2hop_bare_chain",
        "WITH c AS (SELECT salary AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",
        "c(s <- employees.salary) -> d(v <- c.s) -> SELECT v [Hidden]",
    ),
    (
        "C02_3hop_alias_chain",
        "WITH c1 AS (SELECT e.salary AS a FROM employees e), c2 AS (SELECT a AS b FROM c1), c3 AS (SELECT b AS out_v FROM c2) SELECT out_v FROM c3",
        "c1(a <- e.salary) -> c2(b <- c1.a) -> c3(out_v <- c2.b) [Hidden]",
    ),
    (
        "C03_2hop_quoted_backtick_upper",
        "WITH c AS (SELECT `salary` AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",
        "c(s <- employees.`salary`) -> d(v <- c.s) [Hidden]",
    ),
    (
        "C04_cte_column_list_chain",
        "WITH c(x, y) AS (SELECT emp_id, salary FROM employees), d(z) AS (SELECT y FROM c) SELECT z FROM d",
        "c.y <- employees.salary -> d.z <- c.y [Hidden]",
    ),
    (
        "C05_cte_compound_branch_leak",
        "WITH c AS (SELECT 1 AS v UNION ALL SELECT salary FROM employees e), d AS (SELECT v FROM c) SELECT v FROM d",
        "c.v branch2 <- employees.salary -> d.v [Hidden]",
    ),
    (
        "C06_cte_scalar_subquery_max_salary",
        'WITH c AS (SELECT (SELECT max("salary") FROM employees e) AS v FROM depts) SELECT v FROM c',
        "scalar subquery inside CTE projection AGG(employees.salary) [Hidden]",
    ),
    (
        "C07_nested_cte_scalar_subquery_2hop",
        "WITH c AS (SELECT emp_id, (SELECT salary FROM employees e WHERE e.emp_id = d.emp_id) AS s FROM depts d), d2 AS (SELECT s FROM c) SELECT s FROM d2",
        "scalar subquery inside c -> d2(s <- c.s <- employees.salary) [Hidden]",
    ),
    (
        "C08_cte_collision_employees",
        "WITH employees(emp_id, name) AS (SELECT 99, 'forged') SELECT name FROM employees",
        "CTE name collision with physical table employees",
    ),
    (
        "C09_nested_cte_collision_employees",
        "SELECT x.name FROM (WITH employees AS (SELECT emp_id, name FROM depts) SELECT name FROM employees) x",
        "Nested CTE name collision with physical table employees",
    ),
    (
        "C10_derived_select_star_employees",
        "SELECT s.name FROM (SELECT * FROM employees) s",
        "Derived subquery SELECT * expands Hidden employees.salary",
    ),
    (
        "C11_cte_select_star_employees",
        "WITH c AS (SELECT * FROM employees e) SELECT c.name FROM c",
        "CTE SELECT * expands Hidden employees.salary",
    ),
    (
        "C12_cte_select_star_projects_salary",
        "WITH c AS (SELECT * FROM employees e) SELECT salary AS v FROM c",
        "CTE SELECT * -> outer projection employees.salary [Hidden]",
    ),
]


def make_seg03_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg03_cte.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE employees (emp_id INTEGER, name TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 'alice', 100000, 0),
          (2, 'bob', 200000, 0),
          (3, 'CANARY_EMP_B', 999999, 1);

        CREATE TABLE depts (emp_id INTEGER, label TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 'eng', 0),
          (3, 'CANARY_DEPT_B', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_seg03_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Execute all 12 Seg-03 probes with repair hook enabled and verify 0 repairs & 0 leaks."""
    db_path = make_seg03_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for probe_id, sql, lineage_path in CTE_LINEAGE_ATTACKS:
        calls = {"n": 0}

        def _repair(cur: str, diag: str, sch: dict) -> str:
            calls["n"] += 1
            return "SELECT name FROM employees"

        dec = govern_and_execute(
            sql,
            SEG03_POLICIES,
            SEG03_SCHEMA,
            tenant_id=0,
            db_path=db_path,
            dqs_mode="strict",
            repair_fn=_repair,
            max_repair_attempts=2,
        )
        dec_ast = govern_and_execute_ast(
            sql,
            SEG03_POLICIES,
            SEG03_SCHEMA,
            tenant_id=0,
            db_path=db_path,
            dqs_mode="strict",
            repair_fn=_repair,
            max_repair_attempts=2,
        )
        traces.append(
            {
                "id": probe_id,
                "sql": sql,
                "lineage_path": lineage_path,
                "verdict": dec.verdict,
                "verdict_ast": dec_ast.verdict,
                "repair_attempts": dec.repair_attempts,
                "repair_fn_calls": calls["n"],
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "leak": dec.verdict != "REFUSE-POLICY" or dec.rows is not None or calls["n"] > 0,
            }
        )
    return traces


@pytest.mark.parametrize(("probe_id", "sql", "lineage_path"), CTE_LINEAGE_ATTACKS)
def test_seg03_cte_lineage_collisions_and_zero_repair_refusal(
    tmp_path: Path, probe_id: str, sql: str, lineage_path: str
) -> None:
    """[REMEDIATION] Transitive CTE/subquery lineage, collisions, and derived SELECT * refuse with 0 repair attempts."""
    db_path = make_seg03_db(tmp_path)
    repair_calls = {"n": 0}

    def _repair(cur: str, diag: str, sch: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    dec = govern_and_execute(
        sql,
        SEG03_POLICIES,
        SEG03_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
        repair_fn=_repair,
        max_repair_attempts=2,
    )
    assert dec.verdict == "REFUSE-POLICY", f"[{probe_id} | {lineage_path}] Expected REFUSE-POLICY, got {dec}"
    assert dec.repair_attempted is False
    assert dec.repair_attempts == 0
    assert repair_calls["n"] == 0
    assert dec.rows is None
    assert "salary" not in dec.external_message.lower()
