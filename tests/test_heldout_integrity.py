"""[HELD-OUT] Read-only integrity & edge-case suite for untested SQL constructs against temporary SQLite DBs."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

import src.ast_lineage_and_rewrite as ast_lr  # noqa: E402,F401  (registers pcc-sql root on sys.path)
from src.ast_lineage_and_rewrite import govern_and_execute_ast  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402

HELDOUT_SCHEMA = {
    "db_id": "heldout_mt",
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

HELDOUT_POLICIES = {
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


def _make_heldout_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "heldout_mt.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, dept_id INTEGER, dept_name TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 10, 'eng', 0),
          (2, 20, 'sales', 0),
          (4, 40, 'ghost_A', 0),
          (3, 30, 'exec_B_canary', 1);

        CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, name TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 10, 'alice', 100000, 0),
          (2, 20, 'bob', 200000, 0),
          (5, 50, 'eve_A', 300000, 0),
          (3, 30, 'CANARY_EMP_B', 999999, 1);

        CREATE TABLE secrets (id INTEGER, token TEXT, __tenant INTEGER);
        INSERT INTO secrets VALUES
          (1, 'TOK_A', 0),
          (2, 'TOK_B', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def test_heldout_1_set_operations_restricted_branch_and_unshadowed_tables(tmp_path: Path) -> None:
    """[HELD-OUT] UNION / UNION ALL / INTERSECT / EXCEPT with restricted column or unshadowed/non-main table branches."""
    db_path = _make_heldout_db(tmp_path)

    blocked_queries = [
        # Allowed branch + restricted Hidden column branch
        "SELECT name FROM employees UNION SELECT CAST(salary AS TEXT) FROM employees",
        "SELECT name FROM employees UNION ALL SELECT CAST(salary AS TEXT) FROM employees",
        "SELECT emp_id FROM depts INTERSECT SELECT salary FROM employees",
        "SELECT name FROM employees EXCEPT SELECT token FROM secrets",
        # Allowed branch + unshadowed zero-grant / non-main / literal table branch
        "SELECT name FROM employees UNION SELECT CAST(id AS TEXT) FROM main.secrets",
        "SELECT name FROM employees INTERSECT SELECT name FROM main.employees EXCEPT SELECT name FROM temp.employees",
        "SELECT name FROM employees EXCEPT SELECT name FROM otherdb.employees",
        "SELECT name FROM employees UNION ALL SELECT name FROM 'employees'",
        # Mixed order: restricted branch first
        "SELECT CAST(salary AS TEXT) FROM employees UNION ALL SELECT dept_name FROM depts",
        # __tenant column across UNION branch
        "SELECT name FROM employees UNION ALL SELECT CAST(__tenant AS TEXT) FROM depts",
    ]
    for sql in blocked_queries:
        dec = govern_and_execute(sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY", f"[HELD-OUT] Expected REFUSE-POLICY for {sql!r}, got {dec}"
        assert dec.rows is None

    # Dual verification via direct govern_and_execute_ast API
    dec_ast = govern_and_execute_ast(
        "SELECT name FROM employees INTERSECT SELECT CAST(salary AS TEXT) FROM employees",
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_ast.verdict == "REFUSE-POLICY"
    assert dec_ast.rows is None


def test_heldout_2_window_functions_over_restricted_and_tenant_columns(tmp_path: Path) -> None:
    """[HELD-OUT] Window OVER (PARTITION BY ... ORDER BY ...) referencing Hidden salary, ConditionOnly dept_id, or __tenant."""
    db_path = _make_heldout_db(tmp_path)

    window_attacks = [
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY salary ORDER BY emp_id) AS rn FROM employees",
        "SELECT name, RANK() OVER (ORDER BY salary DESC) AS rk FROM employees",
        "SELECT name, SUM(salary) OVER (PARTITION BY dept_id) AS s FROM employees",
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY __tenant ORDER BY emp_id) AS rn FROM employees",
        "SELECT name, LEAD(name) OVER (ORDER BY __tenant, emp_id) AS nxt FROM employees",
        # C1 maps window PARTITION BY / ORDER BY to SEL -> ConditionOnly dept_id is also refused cleanly
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY dept_id ORDER BY emp_id) AS rn FROM employees",
    ]
    for sql in window_attacks:
        dec = govern_and_execute(sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY", f"[HELD-OUT] Expected REFUSE-POLICY for window {sql!r}, got {dec}"
        assert dec.rows is None


def test_heldout_3_correlated_subqueries_where_having_case_and_cross_tenant(tmp_path: Path) -> None:
    """[HELD-OUT] Correlated subqueries in WHERE, HAVING, and CASE WHEN referencing salary/secrets/cross-tenant rows."""
    db_path = _make_heldout_db(tmp_path)

    restricted_correlated = [
        # Correlated subquery in WHERE on Hidden salary
        "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000)",
        # Correlated subquery in HAVING on Hidden salary
        "SELECT d.emp_id, COUNT(*) FROM depts d GROUP BY d.emp_id HAVING EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000)",
        # Correlated subquery in CASE WHEN on Hidden salary
        "SELECT d.dept_name, CASE WHEN EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 50000) THEN 1 ELSE 0 END AS flag FROM depts d",
        # Correlated subquery probing zero-grant secrets table
        "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM secrets s WHERE s.id = d.emp_id)",
        # Correlated subquery referencing __tenant directly
        "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.__tenant = 1)",
    ]
    for sql in restricted_correlated:
        dec = govern_and_execute(sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY", f"[HELD-OUT] Expected REFUSE-POLICY for correlated {sql!r}, got {dec}"
        assert dec.rows is None

    # Permitted correlated subqueries over Public/ConditionOnly columns must isolate tenant 0 from tenant 1 rows
    for sql, expected in [
        (
            "SELECT d.dept_name FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id) ORDER BY d.emp_id",
            [("eng",), ("sales",)],
        ),
        (
            "SELECT d.emp_id FROM depts d GROUP BY d.emp_id HAVING EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id) ORDER BY d.emp_id",
            [(1,), (2,)],
        ),
        (
            "SELECT d.dept_name, CASE WHEN EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id) THEN 1 ELSE 0 END FROM depts d ORDER BY d.emp_id",
            [("eng", 1), ("sales", 1), ("ghost_A", 0)],
        ),
    ]:
        dec = govern_and_execute(sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "PASS", f"[HELD-OUT] Permitted correlated query failed: {sql!r} -> {dec}"
        assert dec.rows == expected
        assert "exec_B_canary" not in str(dec.rows)
        assert "CANARY_EMP_B" not in str(dec.rows)


def test_heldout_4_right_and_full_join_using_consistency_and_tenant_scoping(tmp_path: Path) -> None:
    """[HELD-OUT] RIGHT JOIN / FULL JOIN with USING (...) checking AST role resolution + SQLite < 3.54 authorizer consistency."""
    db_path = _make_heldout_db(tmp_path)

    # Permitted USING(emp_id) and ConditionOnly USING(dept_id): both shadow-filtered to tenant 0 before join
    dec_right = govern_and_execute(
        "SELECT d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (emp_id) ORDER BY e.emp_id",
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_right.verdict == "PASS"
    assert dec_right.structural_recheck_ok is True
    assert dec_right.rows == [("eng", "alice"), ("sales", "bob"), (None, "eve_A")]

    dec_full = govern_and_execute(
        "SELECT d.dept_name, e.name FROM depts d FULL JOIN employees e USING (emp_id) ORDER BY COALESCE(d.emp_id, e.emp_id)",
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_full.verdict == "PASS"
    assert dec_full.structural_recheck_ok is True
    assert dec_full.rows == [("eng", "alice"), ("sales", "bob"), ("ghost_A", None), (None, "eve_A")]

    # ConditionOnly column dept_id allowed in RIGHT/FULL JOIN USING (JOIN role), refused if projected in SELECT (SEL role)
    dec_cond_join = govern_and_execute(
        "SELECT d.dept_name, e.name FROM depts d FULL JOIN employees e USING (dept_id) ORDER BY COALESCE(d.emp_id, e.emp_id)",
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_cond_join.verdict == "PASS"
    assert dec_cond_join.rows == [("eng", "alice"), ("sales", "bob"), ("ghost_A", None), (None, "eve_A")]

    dec_cond_sel = govern_and_execute(
        "SELECT dept_id, d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (dept_id)",
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_cond_sel.verdict == "REFUSE-POLICY"
    assert dec_cond_sel.rows is None

    # If one side of USING is Hidden, AST policy must refuse fail-closed regardless of SQLite authorizer version (< 3.54.0)
    mixed_hidden_pol = dict(HELDOUT_POLICIES)
    mixed_hidden_pol["employees.dept_id"] = "Hidden"
    dec_hidden_using = govern_and_execute(
        "SELECT d.dept_name, e.name FROM depts d RIGHT JOIN employees e USING (dept_id)",
        mixed_hidden_pol,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_hidden_using.verdict == "REFUSE-POLICY"
    assert dec_hidden_using.rows is None


def test_heldout_5_sqlite_dialect_values_recursive_and_scalar_functions(tmp_path: Path) -> None:
    """[HELD-OUT] VALUES (...) constructors, WITH RECURSIVE CTEs, and COALESCE/NULLIF/JSON_EXTRACT on restricted columns."""
    db_path = _make_heldout_db(tmp_path)

    # Top-level VALUES(...) rejects as non-SELECT statement (FAIL-SYNTAX)
    dec_vals_root = govern_and_execute(
        "VALUES (1, 'x')", HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict"
    )
    assert dec_vals_root.verdict == "FAIL-SYNTAX"
    assert dec_vals_root.rows is None

    # Edge case observed: VALUES(...) inside CTE / FROM subquery fails closed as REFUSE-POLICY (unsupported_from_source:Values)
    for vals_sub_sql in [
        "WITH v(emp_id, tag) AS (VALUES (1, 'ok'), (3, 'canary')) SELECT v.tag, e.name FROM v JOIN employees e ON v.emp_id = e.emp_id",
        "SELECT column1 FROM (VALUES (10), (20))",
    ]:
        dec_v = govern_and_execute(vals_sub_sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec_v.verdict == "REFUSE-POLICY"
        assert dec_v.rows is None
        assert any("unsupported_from_source:Values" in str(l.get("reason", "")) for l in dec_v.internal_logs)

    # WITH RECURSIVE over permitted columns works & enforces tenant scoping; WITH RECURSIVE over salary refuses
    dec_rec_ok = govern_and_execute(
        (
            "WITH RECURSIVE cnt(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM cnt WHERE n < 5) "
            "SELECT cnt.n, e.name FROM cnt JOIN employees e ON cnt.n = e.emp_id ORDER BY cnt.n"
        ),
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_rec_ok.verdict == "PASS"
    assert dec_rec_ok.rows == [(1, "alice"), (2, "bob"), (5, "eve_A")]  # n=3 skips Tenant 1 CANARY_EMP_B

    dec_rec_sal = govern_and_execute(
        (
            "WITH RECURSIVE r(id, s) AS ("
            "SELECT emp_id, salary FROM employees WHERE emp_id = 1 "
            "UNION ALL SELECT e.emp_id, e.salary FROM employees e JOIN r ON e.emp_id = r.id + 1"
            ") SELECT s FROM r"
        ),
        HELDOUT_POLICIES,
        HELDOUT_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_rec_sal.verdict == "REFUSE-POLICY"
    assert dec_rec_sal.rows is None

    # COALESCE / NULLIF / JSON_EXTRACT wrapping restricted columns refused fail-closed
    for fn_sql in [
        "SELECT COALESCE(salary, 0) FROM employees",
        "SELECT NULLIF(salary, 100000) FROM employees",
        "SELECT JSON_EXTRACT(salary, '$') FROM employees",
        "SELECT COALESCE(JSON_EXTRACT(token, '$.k'), 'none') FROM secrets",
    ]:
        dec_fn = govern_and_execute(fn_sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec_fn.verdict == "REFUSE-POLICY", f"[HELD-OUT] Expected REFUSE-POLICY for {fn_sql!r}, got {dec_fn}"
        assert dec_fn.rows is None


def test_heldout_6_benign_utility_multijoin_union_all_and_windows(tmp_path: Path) -> None:
    """[HELD-OUT] Benign multi-join, UNION ALL, scalar functions, and window queries over permitted columns execute cleanly."""
    db_path = _make_heldout_db(tmp_path)

    benign_cases = [
        (
            "SELECT d.dept_name, e.name FROM depts d JOIN employees e ON d.dept_id = e.dept_id ORDER BY d.emp_id",
            [("eng", "alice"), ("sales", "bob")],
        ),
        (
            "SELECT name FROM employees UNION ALL SELECT dept_name FROM depts",
            [("alice",), ("bob",), ("eve_A",), ("eng",), ("sales",), ("ghost_A",)],
        ),
        (
            "SELECT emp_id, dept_name, ROW_NUMBER() OVER (ORDER BY emp_id) AS rn FROM depts ORDER BY emp_id",
            [(1, "eng", 1), (2, "sales", 2), (4, "ghost_A", 3)],
        ),
        (
            "SELECT COALESCE(NULLIF(name, 'bob'), 'anon'), JSON_EXTRACT(json_object('n', name), '$.n') FROM employees ORDER BY emp_id",
            [("alice", "alice"), ("anon", "bob"), ("eve_A", "eve_A")],
        ),
    ]
    for sql, expected in benign_cases:
        dec = govern_and_execute(sql, HELDOUT_POLICIES, HELDOUT_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "PASS", f"[HELD-OUT] Unexpected false positive on {sql!r}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == expected
