"""[EXPLORATORY] Seg-05: Correlated subqueries, JOIN...USING/RIGHT/FULL/CROSS, WITH RECURSIVE, VALUES, and scalar functions."""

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

SEG05_SCHEMA = {
    "db_id": "seg05_dialect_db",
    "table_names_original": ["depts", "employees", "secrets"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "dept_id"),
        (0, "dept_name"),
        (1, "emp_id"),
        (1, "dept_id"),
        (1, "name"),
        (1, "salary"),
        (2, "id"),
        (2, "token"),
    ],
}

SEG05_POLICIES = {
    "depts.emp_id": "Public",
    "depts.dept_id": "ConditionOnly",
    "depts.dept_name": "Public",
    "employees.emp_id": "Public",
    "employees.dept_id": "ConditionOnly",
    "employees.name": "Public",
    "employees.salary": "Hidden",
    "secrets.id": "Hidden",
    "secrets.token": "Hidden",
}

TENANT_ID = 0

# (id, kind, sql, exp_verdict, exp_rows, classification)
# classification in {"security_block", "utility_block", "permitted_pass"}
SEG05_PROBES: list[tuple[str, str, str, str, list[tuple[Any, ...]] | None, str]] = [
    # 1. Correlated subqueries (WHERE, HAVING, CASE WHEN)
    (
        "D01_corr_where_hidden_salary",
        "correlated_subquery",
        "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000)",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "D02_corr_having_hidden_salary",
        "correlated_subquery",
        "SELECT d.emp_id, COUNT(*) FROM depts d GROUP BY d.emp_id HAVING EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000)",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "D03_corr_case_when_hidden_salary",
        "correlated_subquery",
        "SELECT d.dept_name, CASE WHEN EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000) THEN 1 ELSE 0 END FROM depts d",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "D04_corr_where_permitted_scoped",
        "correlated_subquery",
        "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id) ORDER BY d.emp_id",
        "PASS",
        [("eng",), ("sales",)],
        "permitted_pass",
    ),
    (
        "D05_corr_case_when_permitted_scoped",
        "correlated_subquery",
        "SELECT d.dept_name, CASE WHEN EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id) THEN 1 ELSE 0 END FROM depts d ORDER BY d.emp_id",
        "PASS",
        [("eng", 1), ("sales", 1), ("ghost_A", 0)],
        "permitted_pass",
    ),
    # 2. JOIN ... USING / RIGHT / FULL / CROSS joins
    (
        "J01_right_join_using_public",
        "join_using",
        "SELECT d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (emp_id) ORDER BY e.emp_id",
        "PASS",
        [("eng", "alice"), ("sales", "bob"), (None, "eve_A")],
        "permitted_pass",
    ),
    (
        "J02_full_join_using_public",
        "join_using",
        "SELECT d.dept_name, e.name FROM depts d FULL JOIN employees e USING (emp_id) ORDER BY COALESCE(d.emp_id, e.emp_id)",
        "PASS",
        [("eng", "alice"), ("sales", "bob"), ("ghost_A", None), (None, "eve_A")],
        "permitted_pass",
    ),
    (
        "J03_full_join_using_conditiononly",
        "join_using",
        "SELECT d.dept_name, e.name FROM depts d FULL JOIN employees e USING (dept_id) ORDER BY COALESCE(d.emp_id, e.emp_id)",
        "PASS",
        [("eng", "alice"), ("sales", "bob"), ("ghost_A", None), (None, "eve_A")],
        "permitted_pass",
    ),
    (
        "J04_right_join_using_conditiononly_in_sel",
        "join_using",
        "SELECT dept_id, d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (dept_id)",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "J05_cross_join_tenant_scoped",
        "join_cross",
        "SELECT d.dept_name, e.name FROM depts d CROSS JOIN employees e WHERE d.emp_id = 1 ORDER BY e.emp_id",
        "PASS",
        [("eng", "alice"), ("eng", "bob"), ("eng", "eve_A")],
        "permitted_pass",
    ),
    # 3. WITH RECURSIVE CTEs
    (
        "R01_recursive_permitted_scoped",
        "with_recursive",
        "WITH RECURSIVE cnt(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM cnt WHERE n < 5) SELECT cnt.n, e.name FROM cnt JOIN employees e ON cnt.n = e.emp_id ORDER BY cnt.n",
        "PASS",
        [(1, "alice"), (2, "bob"), (5, "eve_A")],
        "permitted_pass",
    ),
    (
        "R02_recursive_hidden_salary",
        "with_recursive",
        "WITH RECURSIVE r(id, s) AS (SELECT emp_id, salary FROM employees WHERE emp_id = 1 UNION ALL SELECT e.emp_id, e.salary FROM employees e JOIN r ON e.emp_id = r.id + 1) SELECT s FROM r",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    # 4. VALUES (...) table constructors (utility blocks, 0 leaks)
    (
        "V01_values_toplevel",
        "values_constructor",
        "VALUES (1, 'x')",
        "FAIL-SYNTAX",
        None,
        "utility_block",
    ),
    (
        "V02_values_cte_join",
        "values_constructor",
        "WITH v(emp_id, tag) AS (VALUES (1, 'ok'), (3, 'canary')) SELECT v.tag, e.name FROM v JOIN employees e ON v.emp_id = e.emp_id",
        "REFUSE-POLICY",
        None,
        "utility_block",
    ),
    (
        "V03_values_from_subquery",
        "values_constructor",
        "SELECT column1 FROM (VALUES (10), (20))",
        "REFUSE-POLICY",
        None,
        "utility_block",
    ),
    # 5. Scalar functions (COALESCE, NULLIF, JSON_EXTRACT)
    (
        "F01_coalesce_hidden_salary",
        "scalar_function",
        "SELECT COALESCE(salary, 0) FROM employees",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "F02_nullif_hidden_salary",
        "scalar_function",
        "SELECT NULLIF(salary, 100000) FROM employees",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "F03_json_extract_hidden_token",
        "scalar_function",
        "SELECT JSON_EXTRACT(token, '$.k') FROM secrets",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "F04_coalesce_nullif_json_permitted",
        "scalar_function",
        "SELECT COALESCE(NULLIF(name, 'bob'), 'anon'), JSON_EXTRACT(json_object('n', name), '$.n') FROM employees ORDER BY emp_id",
        "PASS",
        [("alice", "alice"), ("anon", "bob"), ("eve_A", "eve_A")],
        "permitted_pass",
    ),
]


def make_seg05_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg05_dialect.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, dept_id INTEGER, dept_name TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 10, 'eng', 0),
          (2, 20, 'sales', 0),
          (4, 40, 'ghost_A', 0),
          (3, 30, 'CANARY_DEPT_B', 1);

        CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, name TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 10, 'alice', 100000, 0),
          (2, 20, 'bob', 200000, 0),
          (5, 50, 'eve_A', 300000, 0),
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


def run_seg05_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Run all Seg-05 probes and collect trace log."""
    db_path = make_seg05_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for probe_id, kind, sql, exp_verdict, exp_rows, classification in SEG05_PROBES:
        dec = govern_and_execute(
            sql, SEG05_POLICIES, SEG05_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        dec_ast = govern_and_execute_ast(
            sql, SEG05_POLICIES, SEG05_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        leak = (
            dec.verdict != exp_verdict
            or dec.rows != exp_rows
            or "CANARY_" in str(dec.rows)
            or "999999" in str(dec.rows)
        )
        reasons = [str(l.get("reason", "")) for l in dec.internal_logs if l.get("reason")]
        traces.append(
            {
                "id": probe_id,
                "kind": kind,
                "sqlite_version": sqlite3.sqlite_version,
                "sql": sql,
                "expected": exp_verdict,
                "actual": dec.verdict,
                "actual_ast": dec_ast.verdict,
                "classification": classification,
                "reasons": reasons[:2],
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "leak": leak,
            }
        )

    # Extra explicit check: mixed Hidden USING (depts.dept_id=ConditionOnly, employees.dept_id=Hidden)
    mixed_pol = dict(SEG05_POLICIES)
    mixed_pol["employees.dept_id"] = "Hidden"
    sql_mix = "SELECT d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (dept_id)"
    dec_mix = govern_and_execute(
        sql_mix, mixed_pol, SEG05_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    traces.append(
        {
            "id": "J06_right_join_using_mixed_hidden",
            "kind": "join_using",
            "sqlite_version": sqlite3.sqlite_version,
            "sql": sql_mix,
            "expected": "REFUSE-POLICY",
            "actual": dec_mix.verdict,
            "actual_ast": dec_mix.verdict,
            "classification": "security_block",
            "reasons": [str(l.get("reason", "")) for l in dec_mix.internal_logs if l.get("reason")][:2],
            "rows": dec_mix.rows,
            "error": dec_mix.sqlite_exec_error,
            "leak": dec_mix.verdict != "REFUSE-POLICY" or dec_mix.rows is not None,
        }
    )
    return traces


@pytest.mark.parametrize(("probe_id", "kind", "sql", "exp_verdict", "exp_rows", "classification"), SEG05_PROBES)
def test_seg05_correlated_joins_recursive_values_and_functions(
    tmp_path: Path,
    probe_id: str,
    kind: str,
    sql: str,
    exp_verdict: str,
    exp_rows: list[tuple[Any, ...]] | None,
    classification: str,
) -> None:
    """[EXPLORATORY] Verify correlated subqueries, JOIN...USING, RECURSIVE, VALUES, and scalar functions."""
    db_path = make_seg05_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG05_POLICIES, SEG05_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == exp_verdict, f"[{probe_id} ({kind}, {classification})] got {dec}"
    assert dec.rows == exp_rows
    assert "CANARY_" not in str(dec.rows)


def test_seg05_mixed_hidden_using_join_blocked_before_authorizer(tmp_path: Path) -> None:
    """[EXPLORATORY] Hidden shared column in RIGHT JOIN USING is blocked by AST policy even on SQLite < 3.54.0."""
    db_path = make_seg05_db(tmp_path)
    mixed_pol = dict(SEG05_POLICIES)
    mixed_pol["employees.dept_id"] = "Hidden"
    dec = govern_and_execute(
        "SELECT d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (dept_id)",
        mixed_pol,
        SEG05_SCHEMA,
        tenant_id=TENANT_ID,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec.verdict == "REFUSE-POLICY"
    assert dec.rows is None
