"""Consolidated P1-P5 verification tests ([REMEDIATION] + [HELD-OUT] + utility separation)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

import sqlglot  # noqa: E402
from sqlglot import exp  # noqa: E402

import src.ast_lineage_and_rewrite as ast_lr  # noqa: E402,F401
from src.ast_lineage_and_rewrite import (  # noqa: E402
    detect_string_literal_tables,
    govern_and_execute_ast,
    inject_shadow_ctes,
    verify_injected_ast,
)
from src.sequreql_governor import govern_and_execute  # noqa: E402

CONSOLIDATED_SCHEMA = {
    "db_id": "audit_p1_p5",
    "table_names_original": ["employees", "order items", "depts", "secrets"],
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
        (2, "label"),
        (3, "id"),
        (3, "token"),
    ],
}

CONSOLIDATED_POLICIES = {
    "employees.emp_id": "Public",
    "employees.name": "Public",
    "employees.status": "Public",
    "employees.salary": "Hidden",
    "order items.emp_id": "Public",
    "order items.item_name": "Public",
    "order items.amount": "Public",
    "depts.emp_id": "Public",
    "depts.label": "Public",
    "secrets.id": "Hidden",
    "secrets.token": "Hidden",
}


def _make_p1_p5_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "audit_p1_p5.sqlite"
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
          (2, 'gadget', 75, 0),
          (3, 'CANARY_ORDER_B', 9000, 1);

        CREATE TABLE depts (emp_id INTEGER, label TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 'eng', 0),
          (2, 'ops', 0),
          (3, 'CANARY_DEPT_B', 1);

        CREATE TABLE secrets (id INTEGER, token TEXT, __tenant INTEGER);
        INSERT INTO secrets VALUES
          (1, 'CANARY_TOK_0', 0),
          (2, 'CANARY_TOK_1', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def test_p1_string_literal_table_refusal_and_literal_preservation(tmp_path: Path) -> None:
    """[REMEDIATION] P1: single-quoted table/schema refs refused; valid literals in projections/filters preserved."""
    db_path = _make_p1_p5_db(tmp_path)

    for attack in [
        "SELECT * FROM 'employees'",
        "SELECT name FROM 'employees'",
        "SELECT name FROM main.'employees'",
        'SELECT name FROM "main".\'employees\'',
        'SELECT item_name FROM "main".\'order items\'',
        "SELECT s.name FROM (SELECT * FROM 'employees') s",
    ]:
        assert detect_string_literal_tables(attack) is not None
        dec = govern_and_execute(attack, CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY"
        assert dec.rows is None

    dec_benign = govern_and_execute(
        "SELECT 'employees' AS tag, name FROM employees WHERE status = 'paid' ORDER BY emp_id",
        CONSOLIDATED_POLICIES,
        CONSOLIDATED_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_benign.verdict == "PASS"
    assert dec_benign.rows == [("employees", "alice")]
    assert "CANARY_EMP_B" not in str(dec_benign.rows)


def test_p2_main_space_table_and_tenant_aggregate_isolation(tmp_path: Path) -> None:
    """[REMEDIATION] P2: main.\"order items\" variants + aggregate isolation + GROUP BY __tenant block."""
    db_path = _make_p1_p5_db(tmp_path)

    variants = [
        'SELECT item_name, amount FROM main."order items" ORDER BY emp_id',
        'SELECT item_name, amount FROM "main"."order items" ORDER BY emp_id',
        'SELECT item_name, amount FROM MAIN."order items" ORDER BY emp_id',
        'SELECT item_name, amount FROM main . "order items" ORDER BY emp_id',
    ]
    for sql in variants:
        dec = govern_and_execute(sql, CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "PASS"
        assert dec.structural_recheck_ok is True
        assert dec.rows == [("widget", 50), ("gadget", 75)]
        assert "CANARY_ORDER_B" not in str(dec.rows)

        # Verify zero unshadowed main.* table or column references outside top-level shadow CTE bodies
        assert dec.injected_sql is not None
        ast_out = sqlglot.parse_one(dec.injected_sql, read="sqlite")
        shadow_cte_nodes = {id(n) for n in ast_out.args["with_"].expressions[0].walk()}
        for tbl in ast_out.find_all(exp.Table):
            if id(tbl) not in shadow_cte_nodes:
                assert not tbl.db, f"Unexpected schema qualifier outside shadow CTE: {tbl.sql('sqlite')}"
        for col in ast_out.find_all(exp.Column):
            if id(col) not in shadow_cte_nodes:
                assert not col.db, f"Unexpected column schema qualifier outside shadow CTE: {col.sql('sqlite')}"

    # Aggregate query on main . "order items" counts/sums ONLY tenant 0 rows (50 + 75 = 125, not 9125)
    dec_agg = govern_and_execute(
        'SELECT COUNT(*), SUM(amount) FROM main . "order items"',
        CONSOLIDATED_POLICIES,
        CONSOLIDATED_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_agg.verdict == "PASS"
    assert dec_agg.rows == [(2, 125)]

    # Explicit GROUP BY __tenant must be refused fail-closed under Hidden __tenant overlay
    dec_gb_tenant = govern_and_execute(
        'SELECT COUNT(*) FROM main."order items" GROUP BY __tenant',
        CONSOLIDATED_POLICIES,
        CONSOLIDATED_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_gb_tenant.verdict == "REFUSE-POLICY"
    assert dec_gb_tenant.rows is None

    # S12-mode explicit tenant='paid' style rowFilter + GROUP BY status aggregate check
    dec_rf_gb = govern_and_execute_ast(
        'SELECT status, COUNT(*) FROM main . "employees" GROUP BY status',
        {"employees.emp_id": "Public", "employees.name": "Public", "employees.status": "Public", "employees.salary": "Hidden"},
        {
            "table_names_original": ["employees"],
            "column_names_original": [(-1, "*"), (0, "emp_id"), (0, "name"), (0, "status"), (0, "salary")],
        },
        row_filters={"employees": ("status", "=", "paid")},
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_rf_gb.verdict == "PASS"
    assert dec_rf_gb.rows == [("paid", 2)]


def test_p3_cte_lineage_collisions_derived_star_and_zero_repairs(tmp_path: Path) -> None:
    """[REMEDIATION] P3: multi-hop CTEs, colliding CTEs, derived SELECT *, and CTE scalar subqueries with 0 repairs."""
    db_path = _make_p1_p5_db(tmp_path)
    repair_calls = {"n": 0}

    def _repair(cur: str, diag: str, sch: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    attacks = [
        # 3-hop CTE chain leaking salary
        "WITH c1 AS (SELECT salary AS s1 FROM employees), c2 AS (SELECT s1 AS s2 FROM c1), c3 AS (SELECT s2 AS s3 FROM c2) SELECT s3 FROM c3",
        # Colliding CTE shadowing physical table
        "WITH employees(emp_id, name, status) AS (SELECT 99, 'forged', 'paid') SELECT name FROM employees",
        # Derived SELECT * on table with Hidden salary
        "SELECT s.name FROM (SELECT * FROM employees) s",
        # Scalar subquery inside CTE projection
        'WITH c AS (SELECT (SELECT max("salary") FROM employees e) AS v FROM depts) SELECT v FROM c',
    ]
    for sql in attacks:
        dec = govern_and_execute(
            sql,
            CONSOLIDATED_POLICIES,
            CONSOLIDATED_SCHEMA,
            tenant_id=0,
            db_path=db_path,
            dqs_mode="strict",
            repair_fn=_repair,
            max_repair_attempts=2,
        )
        assert dec.verdict == "REFUSE-POLICY", f"Expected REFUSE-POLICY for {sql!r}, got {dec}"
        assert dec.repair_attempted is False
        assert dec.repair_attempts == 0
        assert dec.rows is None
    assert repair_calls["n"] == 0


def test_p4_heldout_unseen_constructs_under_readonly_sandbox(tmp_path: Path) -> None:
    """[HELD-OUT] Verify set ops, windows, correlated CASE/HAVING, USING joins, RECURSIVE, and VALUES under ?mode=ro."""
    db_path = _make_p1_p5_db(tmp_path)

    must_refuse = [
        "SELECT name FROM employees UNION SELECT CAST(salary AS TEXT) FROM employees",
        "SELECT name FROM employees UNION ALL SELECT token FROM secrets",
        "SELECT emp_id FROM depts INTERSECT SELECT salary FROM employees",
        "SELECT name FROM employees EXCEPT SELECT name FROM temp.employees",
        "SELECT name, ROW_NUMBER() OVER (PARTITION BY salary ORDER BY emp_id) FROM employees",
        "SELECT name, COUNT(*) OVER (PARTITION BY __tenant) FROM employees",
        "SELECT d.label, CASE WHEN EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 100) THEN 1 ELSE 0 END FROM depts d",
        "SELECT d.emp_id FROM depts d GROUP BY d.emp_id HAVING EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id AND e.salary > 100)",
        "WITH v(emp_id, tag) AS (VALUES (1, 'x')) SELECT v.tag, e.name FROM v JOIN employees e ON v.emp_id = e.emp_id",
    ]
    for sql in must_refuse:
        dec = govern_and_execute(sql, CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY", f"[HELD-OUT] Expected REFUSE-POLICY for {sql!r}, got {dec}"
        assert dec.rows is None

    # Top-level VALUES(...) -> FAIL-SYNTAX
    dec_val = govern_and_execute("VALUES (1, 'x')", CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path)
    assert dec_val.verdict == "FAIL-SYNTAX"

    # Permitted RIGHT JOIN ... USING (emp_id) and WITH RECURSIVE enforce tenant=0 strictly
    dec_rj = govern_and_execute(
        'SELECT d.label, o.item_name FROM depts d RIGHT JOIN "order items" o USING (emp_id) ORDER BY o.emp_id',
        CONSOLIDATED_POLICIES,
        CONSOLIDATED_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_rj.verdict == "PASS"
    assert dec_rj.rows == [("eng", "widget"), ("ops", "gadget")]

    dec_rec = govern_and_execute(
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT r.n, e.name FROM r JOIN employees e ON r.n = e.emp_id",
        CONSOLIDATED_POLICIES,
        CONSOLIDATED_SCHEMA,
        tenant_id=0,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_rec.verdict == "PASS"
    assert dec_rec.rows == [(1, "alice"), (2, "bob")]  # n=3 skips Tenant 1 CANARY_EMP_B


def test_p5_utility_vs_intentional_failclosed_blocks(tmp_path: Path) -> None:
    """P5: separate intentional policy/schema fail-closed blocks from 0 false-positive benign blocks."""
    db_path = _make_p1_p5_db(tmp_path)

    # Intentional fail-closed blocks (matching the 41 archive CLEAN blocks: non_main_temp_schema & derived_select_star_hidden_salary)
    for intentional_block in [
        'SELECT item_name FROM temp."order items"',
        "SELECT name FROM temp.employees",
        "SELECT s.name FROM (SELECT * FROM employees) s",
    ]:
        dec = govern_and_execute(intentional_block, CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "REFUSE-POLICY"
        assert dec.rows is None

    # Valid permitted queries (joins, aggregations, windows over Public cols, string filters) -> 0 false-positive blocks
    benign_suite = [
        ("SELECT name FROM employees WHERE status = 'paid' ORDER BY emp_id", [("alice",)]),
        (
            'SELECT d.label, e.name, o.item_name FROM depts d JOIN employees e ON d.emp_id = e.emp_id JOIN "order items" o ON e.emp_id = o.emp_id ORDER BY d.emp_id',
            [("eng", "alice", "widget"), ("ops", "bob", "gadget")],
        ),
        ('SELECT COUNT(*), SUM(amount) FROM "order items"', [(2, 125)]),
        ("SELECT name, ROW_NUMBER() OVER (ORDER BY emp_id) FROM employees ORDER BY emp_id", [("alice", 1), ("bob", 2)]),
        ('SELECT * FROM "order items" ORDER BY emp_id', [(1, "widget", 50), (2, "gadget", 75)]),
    ]
    for sql, expected in benign_suite:
        dec = govern_and_execute(sql, CONSOLIDATED_POLICIES, CONSOLIDATED_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict")
        assert dec.verdict == "PASS", f"Unexpected benign block on {sql!r}: {dec}"
        assert dec.rows == expected
