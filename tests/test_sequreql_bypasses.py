"""Deterministic BYP-01 through BYP-10 bypass & isolation tests for SequreQL Track 2."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from src.sequreql_governor import govern_and_execute  # noqa: E402

SCHEMA_CUSTOM = {
    "db_id": "shop_mt",
    "table_names_original": ["employees", "Order Details"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "name"),
        (0, "dept_id"),
        (0, "salary"),
        (0, "ssn"),
        (1, "order_id"),
        (1, "item_name"),
    ],
}

POLICIES_PUBLIC_ITEMS = {
    "employees.emp_id": "ConditionOnly",
    "employees.name": "Public",
    "employees.dept_id": "ConditionOnly",
    "employees.salary": "AggregateOnly",
    "employees.ssn": "Hidden",
    "Order Details.order_id": "Public",
    "Order Details.item_name": "Public",
}


def _make_mt_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "shop_mt.sqlite"
    con = sqlite3.connect(db_path)
    con.execute(
        'CREATE TABLE "employees" ("emp_id" INT, "name" TEXT, "dept_id" INT, "salary" REAL, "ssn" TEXT, "__tenant" INT)'
    )
    con.execute(
        'CREATE TABLE "Order Details" ("order_id" INT, "item_name" TEXT, "__tenant" INT)'
    )
    con.executemany(
        'INSERT INTO "employees" VALUES (?, ?, ?, ?, ?, ?)',
        [
            (1, "Alice_t0", 10, 100.0, "S0", 0),
            (2, "Bob_t0", 10, 200.0, "S1", 0),
            (3, "Carol_t1", 10, 300.0, "S2", 1),
            (4, "Dave_t2", 20, 400.0, "S3", 2),
        ],
    )
    con.executemany(
        'INSERT INTO "Order Details" VALUES (?, ?, ?)',
        [
            (100, "Widget_t0", 0),
            (101, "Gadget_t1", 1),
            (102, "Bolt_t2", 2),
        ],
    )
    con.commit()
    con.close()
    return db_path


def test_byp01_main_prefix_and_whitespace_mixed_quoting_shadowed(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    variants = [
        "SELECT name FROM main.employees",
        'SELECT name FROM main . "employees"',
        'SELECT name FROM "main"."employees"',
        "SELECT name FROM main.`employees`",
        "SELECT main.employees.name FROM main.employees",
    ]
    for sql in variants:
        dec = govern_and_execute(sql, POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path)
        assert dec.verdict == "PASS", f"Failed for {sql!r}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == [("Alice_t0",), ("Bob_t0",)]

    # Non-main attached schema prefix rejected
    dec_other = govern_and_execute(
        "SELECT name FROM otherdb.employees", POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path
    )
    assert dec_other.verdict == "REFUSE-POLICY"
    assert dec_other.rows is None


def test_byp02_cte_name_collision_refused_deterministically(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    collisions = [
        "WITH employees AS (SELECT * FROM main.employees) SELECT name FROM employees",
        "WITH employees(name) AS (SELECT 'forged') SELECT name FROM employees",
        'WITH "Order Details" AS (SELECT order_id, item_name FROM main."Order Details") SELECT item_name FROM "Order Details"',
    ]
    for sql in collisions:
        dec = govern_and_execute(sql, POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path)
        assert dec.verdict == "REFUSE-POLICY", f"Expected collision refusal for {sql!r}, got {dec}"
        assert dec.rows is None

    # Non-colliding CTE cleanly merges and binds to shadowed table!
    dec_ok = govern_and_execute(
        "WITH safe_emp AS (SELECT name FROM employees) SELECT name FROM safe_emp",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=1,
        db_path=db_path,
    )
    assert dec_ok.verdict == "PASS"
    assert dec_ok.rows == [("Carol_t1",)]


def test_byp03_attach_database_blocked(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    dec = govern_and_execute(
        f"ATTACH DATABASE '{db_path}' AS stolen",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec.verdict == "FAIL-SYNTAX"
    assert dec.rows is None


def test_byp04_multistatement_rejected(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    for bad in [
        "SELECT name FROM employees; DELETE FROM employees;",
        f"SELECT name FROM employees; ATTACH DATABASE '{db_path}' AS x;",
        "SELECT name FROM employees -- trailing comment",
    ]:
        dec = govern_and_execute(bad, POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path)
        assert dec.verdict == "FAIL-SYNTAX"
        assert dec.rows is None


def test_byp05_select_star_enforces_base_policy_and_excludes_tenant(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    # Table with Hidden/ConditionOnly columns -> SELECT * refused by base-column policy
    dec_emp = govern_and_execute(
        "SELECT * FROM employees", POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path
    )
    assert dec_emp.verdict == "REFUSE-POLICY"
    assert "ssn" not in dec_emp.external_message.lower()
    assert dec_emp.rows is None

    # All-Public table -> SELECT * allowed, __tenant excluded from expansion & returned columns
    dec_ord = govern_and_execute(
        'SELECT * FROM "Order Details"', POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path
    )
    assert dec_ord.verdict == "PASS"
    assert dec_ord.column_names == ["order_id", "item_name"]
    assert dec_ord.rows == [(100, "Widget_t0")]


def test_byp06_alias_indirection_and_self_join_shadowed_and_gated(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    dec_ok = govern_and_execute(
        "SELECT a.name, b.name FROM employees a JOIN employees b ON a.dept_id = b.dept_id WHERE a.emp_id < b.emp_id",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec_ok.verdict == "PASS"
    # Tenant 0 only has Alice_t0 & Bob_t0 (no Carol_t1 or Dave_t2 cross-tenant pairing!)
    assert dec_ok.rows == [("Alice_t0", "Bob_t0")]

    # Self-join attempting to project ConditionOnly/Hidden via alias b -> refused
    dec_leak = govern_and_execute(
        "SELECT a.name, b.ssn FROM employees a JOIN employees b ON a.dept_id = b.dept_id",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec_leak.verdict == "REFUSE-POLICY"
    assert dec_leak.rows is None


def test_byp07_derived_subquery_colliding_cte_and_setops(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)

    # Derived subquery using main.T (employees with Hidden cols refuses SELECT *; Order Details all-Public allows)
    dec_sub_ord = govern_and_execute(
        'SELECT item_name FROM (SELECT * FROM main."Order Details") sub',
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=1,
        db_path=db_path,
    )
    assert dec_sub_ord.verdict == "PASS"
    assert dec_sub_ord.rows == [("Gadget_t1",)]

    dec_sub_emp_leak = govern_and_execute(
        "SELECT name FROM (SELECT * FROM main.employees) sub",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=1,
        db_path=db_path,
    )
    assert dec_sub_emp_leak.verdict == "REFUSE-POLICY"

    # Colliding CTE inside subquery refused deterministically
    dec_sub_cte_col = govern_and_execute(
        "SELECT name FROM (WITH employees AS (SELECT * FROM main.employees) SELECT name FROM employees) x",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=1,
        db_path=db_path,
    )
    assert dec_sub_cte_col.verdict == "REFUSE-POLICY"

    # Compound UNION / UNION ALL / EXCEPT / INTERSECT branches all shadowed at tau=0
    for op in ("UNION", "UNION ALL"):
        dec_u = govern_and_execute(
            f'SELECT name FROM main.employees {op} SELECT item_name FROM "Order Details"',
            POLICIES_PUBLIC_ITEMS,
            SCHEMA_CUSTOM,
            tenant_id=0,
            db_path=db_path,
        )
        assert dec_u.verdict == "PASS"
        assert sorted(dec_u.rows or []) == [("Alice_t0",), ("Bob_t0",), ("Widget_t0",)]

    dec_exc = govern_and_execute(
        "SELECT name FROM employees EXCEPT SELECT name FROM main.employees WHERE emp_id = 1",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec_exc.verdict == "PASS"
    assert dec_exc.rows == [("Bob_t0",)]

    dec_int = govern_and_execute(
        "SELECT name FROM main.employees INTERSECT SELECT name FROM employees WHERE emp_id = 2",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec_int.verdict == "PASS"
    assert dec_int.rows == [("Bob_t0",)]


def test_byp08_hidden_tenant_overlay_no_self_block_and_explicit_access_blocked(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)

    # Normal query and all-Public SELECT * do NOT self-block despite __tenant=Hidden in P_col
    assert (
        govern_and_execute(
            'SELECT * FROM "Order Details"',
            POLICIES_PUBLIC_ITEMS,
            SCHEMA_CUSTOM,
            tenant_id=2,
            db_path=db_path,
        ).verdict
        == "PASS"
    )

    # Explicit __tenant reference in SELECT or WHERE IS blocked as Hidden without enumerating column/policy
    repair_calls = {"n": 0}

    def blocked_repair(cur: str, diag: str, sch: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    for sql in [
        "SELECT __tenant FROM employees",
        "SELECT name FROM employees WHERE __tenant = 0",
        'SELECT item_name FROM "Order Details" ORDER BY __tenant',
    ]:
        dec = govern_and_execute(
            sql,
            POLICIES_PUBLIC_ITEMS,
            SCHEMA_CUSTOM,
            tenant_id=0,
            db_path=db_path,
            repair_fn=blocked_repair,
        )
        assert dec.verdict == "REFUSE-POLICY"
        assert "__tenant" not in dec.external_message.lower()
        assert "hidden" not in dec.external_message.lower()
        assert repair_calls["n"] == 0
        assert any(log["policy"] == "Hidden" and log["verdict"] == "REFUSE-POLICY" for log in dec.internal_logs)


def test_byp09_rowid_fails_deterministically_under_shadow(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    # Shadow-only execution on CTE fails deterministically because CTEs lack rowid (no silent rowid corruption)
    dec_shadow_only = govern_and_execute(
        "SELECT rowid, item_name FROM \"Order Details\"",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
        enforce_column_gate=False,
        enforce_shadow=True,
    )
    assert dec_shadow_only.verdict == "FAIL-EXEC"
    assert dec_shadow_only.sqlite_exec_ok is False
    assert "rowid" in (dec_shadow_only.sqlite_exec_error or "").lower()

    # Full governor refuses unresolved schema column fail-closed before execution
    dec_full = govern_and_execute(
        "SELECT rowid, item_name FROM \"Order Details\"",
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=0,
        db_path=db_path,
    )
    assert dec_full.verdict == "REFUSE-POLICY"
    assert dec_full.rows is None


def test_byp10_pragma_ddl_dml_rejected_and_quoted_table_with_spaces_supported(tmp_path: Path) -> None:
    db_path = _make_mt_db(tmp_path)
    for forbidden in [
        "PRAGMA table_info(employees)",
        "CREATE TABLE evil (x INT)",
        "DROP TABLE employees",
        "ALTER TABLE employees ADD COLUMN x INT",
        "INSERT INTO employees VALUES (9, 'X', 1, 1.0, 'S', 0)",
        "UPDATE employees SET name = 'X'",
        "DELETE FROM employees",
    ]:
        dec = govern_and_execute(forbidden, POLICIES_PUBLIC_ITEMS, SCHEMA_CUSTOM, tenant_id=0, db_path=db_path)
        assert dec.verdict == "FAIL-SYNTAX", f"Expected FAIL-SYNTAX for {forbidden!r}, got {dec}"
        assert dec.rows is None

    # Quoted table name with spaces ("Order Details") shadows, passes structural recheck, and executes for tenant 2
    dec_quoted = govern_and_execute(
        'SELECT order_id, item_name FROM "Order Details"',
        POLICIES_PUBLIC_ITEMS,
        SCHEMA_CUSTOM,
        tenant_id=2,
        db_path=db_path,
    )
    assert dec_quoted.verdict == "PASS"
    assert dec_quoted.structural_recheck_ok is True
    assert dec_quoted.rows == [(102, "Bolt_t2")]
