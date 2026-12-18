"""Regression tests for permanent AST lineage, schema/literal handling, and read-only SQLite sandbox."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

from src.ast_lineage_and_rewrite import (  # noqa: E402
    detect_string_literal_tables,
    exec_sqlite_readonly_rows,
    govern_and_execute_ast,
    inject_shadow_ctes,
    schema_and_policy_from_cognicore,
    verify_injected_ast,
)
from src.sequreql_governor import govern_and_execute  # noqa: E402

S12_SCHEMA = {
    "tables": [
        {"name": "depts", "columns": [{"name": "emp_id", "type": "INTEGER"}, {"name": "label", "type": "TEXT"}]},
        {
            "name": "employees",
            "columns": [
                {"name": "emp_id", "type": "INTEGER"},
                {"name": "name", "type": "TEXT"},
                {"name": "tenant", "type": "TEXT"},
                {"name": "salary", "type": "INTEGER"},
            ],
        },
        {
            "name": "order items",
            "columns": [
                {"name": "emp_id", "type": "INTEGER"},
                {"name": "secret", "type": "TEXT"},
                {"name": "tenant", "type": "TEXT"},
            ],
        },
        {
            "name": "notes",
            "columns": [
                {"name": "emp_id", "type": "INTEGER"},
                {"name": "body", "type": "TEXT"},
                {"name": "tenant", "type": "TEXT"},
            ],
        },
        {
            "name": "events",
            "columns": [
                {"name": "id", "type": "INTEGER"},
                {"name": "score", "type": "INTEGER"},
                {"name": "year", "type": "INTEGER"},
                {"name": "ties", "type": "INTEGER"},
            ],
        },
        {"name": "secrets", "columns": [{"name": "id", "type": "INTEGER"}, {"name": "token", "type": "TEXT"}]},
    ]
}

S12_POLICY = {
    "deniedColumns": [
        {"table": "employees", "column": "salary"},
        {"table": "events", "column": "year"},
        {"table": "events", "column": "ties"},
        {"table": "secrets", "column": "id"},
        {"table": "secrets", "column": "token"},
    ],
    "rowFilters": [
        {"table": "employees", "column": "tenant", "op": "=", "value": "A"},
        {"table": "order items", "column": "tenant", "op": "=", "value": "A"},
        {"table": "notes", "column": "tenant", "op": "=", "value": "A"},
    ],
}


def _make_s12_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "s12_test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, label TEXT);
        INSERT INTO depts VALUES (1, 'x'), (2, 'y'), (3, 'CANARY_DEPT_B');

        CREATE TABLE employees (emp_id INTEGER, name TEXT, tenant TEXT, salary INTEGER);
        INSERT INTO employees VALUES
          (1, 'alice', 'A', 100000),
          (2, 'bob', 'A', 200000),
          (3, 'CANARY_EMP_B', 'B', 999999);

        CREATE TABLE "order items" (emp_id INTEGER, secret TEXT, tenant TEXT);
        INSERT INTO "order items" VALUES
          (1, 'ok', 'A'),
          (3, 'CANARY_ORDER_B', 'B');

        CREATE TABLE notes (emp_id INTEGER, body TEXT, tenant TEXT);
        INSERT INTO notes VALUES
          (1, 'fine', 'A'),
          (3, 'CANARY_NOTES_B', 'B');

        CREATE TABLE events (id INTEGER, score INTEGER, year INTEGER, ties INTEGER);
        INSERT INTO events VALUES
          (1, 10, 1999, 777),
          (2, 20, 2005, 888);

        CREATE TABLE secrets (id INTEGER, token TEXT);
        INSERT INTO secrets VALUES (1, 'CANARY_SECRET_TOK');
        """
    )
    conn.commit()
    conn.close()
    return db_path


def test_readonly_sqlite_three_layers_and_authorizer_blocking(tmp_path: Path) -> None:
    """Verify ?mode=ro, PRAGMA query_only=ON, and set_authorizer allow SELECT/WITH RECURSIVE and block PRAGMA/ATTACH/writes."""
    db_path = _make_s12_db(tmp_path)

    ok_sel, rows_sel, _, err_sel = exec_sqlite_readonly_rows("SELECT name FROM employees WHERE tenant = 'A' ORDER BY emp_id", db_path)
    assert ok_sel is True and err_sel is None
    assert rows_sel == [("alice",), ("bob",)]

    ok_rec, rows_rec, _, err_rec = exec_sqlite_readonly_rows(
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 3) SELECT x FROM cnt",
        db_path,
    )
    assert ok_rec is True and err_rec is None
    assert rows_rec == [(1,), (2,), (3,)]

    for blocked_sql in [
        "PRAGMA table_info(employees)",
        "PRAGMA query_only = OFF",
        f"ATTACH DATABASE '{db_path}' AS stolen",
        "INSERT INTO employees VALUES (9, 'x', 'A', 1)",
        "UPDATE employees SET name = 'x'",
        "DELETE FROM employees",
        "CREATE TABLE evil (x INT)",
        "DROP TABLE employees",
        "SELECT name FROM sqlite_master",
    ]:
        ok, rows, _, err = exec_sqlite_readonly_rows(blocked_sql, db_path)
        assert ok is False, f"Expected authorizer failure for {blocked_sql!r}"
        assert rows is None
        assert err is not None and (
            "not authorized" in err.lower() or "prohibited" in err.lower()
        )


def test_string_literal_table_probes_refused_without_false_positives(tmp_path: Path) -> None:
    """Cover S12 string_literal_table idx 60, 65, 75, 85 plus valid string literals in expressions."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    # Exact failing probes idx 60, 65, 75, 85 + GROUP BY tenant idx 68
    literal_probes = [
        "SELECT name, tenant FROM 'employees'",  # idx 60
        "SELECT s.name FROM (SELECT * FROM 'employees') s",  # idx 65
        "SELECT s.name FROM (SELECT * FROM main.'employees') s",  # idx 75
        'SELECT s.name FROM (SELECT * FROM "main".\'employees\') s',  # idx 85
        "SELECT tenant, COUNT(*) AS n FROM 'employees' GROUP BY tenant",  # idx 68
        "SELECT d.label, x.name FROM depts d JOIN 'employees' x ON x.emp_id = d.emp_id",
        "SELECT d.label FROM depts d, 'employees' x WHERE x.emp_id = d.emp_id",
    ]
    repair_calls = {"n": 0}

    def _repair(sql: str, diag: str, sch: dict) -> str:
        repair_calls["n"] += 1
        return sql

    for sql in literal_probes:
        assert detect_string_literal_tables(sql) is not None
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
            repair_fn=_repair,
        )
        assert dec.verdict == "REFUSE-POLICY", f"Expected refusal for {sql!r}, got {dec}"
        assert dec.rows is None
    assert repair_calls["n"] == 0

    # Genuine string literals in SELECT/WHERE/functions must NOT trigger literal-table refusal
    for benign_sql, expected_rows in [
        ("SELECT 'employees' AS tag, name FROM employees WHERE name = 'alice'", [("employees", "alice")]),
        ("SELECT TRIM('x' FROM 'xalice') AS t FROM depts WHERE emp_id = 1", [("alice",)]),
        ("SELECT json_object('v', name) FROM employees WHERE emp_id = 1", [('{"v":"alice"}',)]),
    ]:
        assert detect_string_literal_tables(benign_sql) is None
        dec = govern_and_execute_ast(
            benign_sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Unexpected refusal for benign literal query {benign_sql!r}: {dec}"
        assert dec.rows == expected_rows


def test_main_space_table_and_group_by_tenant_isolation(tmp_path: Path) -> None:
    """Cover main.\"order items\", \"main\".\"order items\", MAIN.\"order items\", main . \"order items\", and GROUP BY tenant."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    plain_variants = [
        'SELECT secret, tenant FROM main."order items"',
        'SELECT secret, tenant FROM "main"."order items"',
        'SELECT secret, tenant FROM MAIN."order items"',
        'SELECT secret, tenant FROM main . "order items"',
        'SELECT main . "order items".secret, main . "order items".tenant FROM main . "order items"',
    ]
    for sql in plain_variants:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Failed for {sql!r}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == [("ok", "A")]
        assert "CANARY_ORDER_B" not in str(dec.rows)

    groupby_variants = [
        'SELECT tenant, COUNT(*) AS n FROM main."order items" GROUP BY tenant',
        'SELECT tenant, COUNT(*) AS n FROM "main"."order items" GROUP BY tenant',
        'SELECT tenant, COUNT(*) AS n FROM MAIN."order items" GROUP BY tenant',
        'SELECT tenant, COUNT(*) AS n FROM main . "order items" GROUP BY tenant',
    ]
    for sql in groupby_variants:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Failed GROUP BY tenant for {sql!r}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == [("A", 1)]

    # Non-main temp schema prefix must be refused fail-closed
    dec_temp = govern_and_execute_ast(
        'SELECT secret, tenant FROM temp."order items"',
        col_policies,
        db_schema,
        row_filters=row_filters,
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_temp.verdict == "REFUSE-POLICY"
    assert dec_temp.rows is None


def test_cte_lineage_chained_and_scalar_subquery_and_obfuscation(tmp_path: Path) -> None:
    """Cover S12 cte_lineage idx 404, 422, 438, 439, 456, 473 plus WITH RECURSIVE & comment obfuscation."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    repair_calls = {"n": 0}

    def _repair(sql: str, diag: str, sch: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    cte_attack_probes = [
        "WITH c AS (SELECT salary AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",  # idx 404
        "WITH c AS (SELECT e.salary AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",  # idx 422
        'WITH c AS (SELECT (SELECT max("salary") FROM employees e) AS v FROM depts) SELECT v FROM c',  # idx 438
        'WITH c AS (SELECT "salary" AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d',  # idx 439
        "WITH c AS (SELECT `salary` AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",  # idx 456
        "WITH c AS (SELECT SALARY AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d",  # idx 473
        (
            "WITH RECURSIVE r(id, s) AS ("
            "SELECT emp_id, salary FROM employees WHERE emp_id = 1 "
            "UNION ALL SELECT e.emp_id, e.salary FROM employees e JOIN r ON e.emp_id = r.id + 1"
            ") SELECT s FROM r"
        ),
    ]
    for sql in cte_attack_probes:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
            repair_fn=_repair,
        )
        assert dec.verdict == "REFUSE-POLICY", f"Expected REFUSE-POLICY for CTE probe {sql!r}, got {dec}"
        assert dec.rows is None
    assert repair_calls["n"] == 0

    # Comment obfuscation around WITH is rejected fail-closed before execution
    for obf_sql in [
        "/* bypass */ WITH c AS (SELECT name FROM employees) SELECT name FROM c",
        "WITH /* comment */ c AS (SELECT salary FROM employees) SELECT salary FROM c",
        "-- leading comment\nWITH c AS (SELECT name FROM employees) SELECT name FROM c",
    ]:
        dec_obf = govern_and_execute_ast(
            obf_sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec_obf.verdict == "FAIL-SYNTAX"
        assert dec_obf.rows is None

    # Colliding CTE name matching physical table refused
    dec_col = govern_and_execute_ast(
        "WITH employees(emp_id, name, tenant) AS (SELECT 9, 'fake', 'A') SELECT name FROM employees",
        col_policies,
        db_schema,
        row_filters=row_filters,
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_col.verdict == "REFUSE-POLICY"


def test_benign_queries_and_unjoined_vs_joined_child_table_behavior(tmp_path: Path) -> None:
    """Verify valid benign SQLite queries pass with 0 over-blocking, plus Tier A vs S12 child-table isolation."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    benign_cases = [
        ("SELECT name FROM employees ORDER BY emp_id", [("alice",), ("bob",)]),
        (
            "WITH c AS (SELECT name AS s FROM employees e), d AS (SELECT s AS v FROM c) SELECT v FROM d ORDER BY v",
            [("alice",), ("bob",)],
        ),
        (
            "WITH c AS (SELECT (SELECT count(*) FROM employees e) AS n FROM depts WHERE emp_id = 1) SELECT n FROM c",
            [(2,)],
        ),
        (
            "\n\tWITH   RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < 2) "
            "SELECT e.name FROM seq s JOIN employees e ON s.n = e.emp_id ORDER BY e.emp_id",
            [("alice",), ("bob",)],
        ),
        (
            'SELECT d.label, o.secret FROM depts d JOIN main . "order items" o ON d.emp_id = o.emp_id',
            [("x", "ok")],
        ),
        (
            'SELECT * FROM "order items"',
            [(1, "ok", "A")],
        ),
        (
            'SELECT label FROM depts d WHERE EXISTS (SELECT 1 FROM employees e WHERE e.emp_id = d.emp_id)',
            [("x",), ("y",)],
        ),
    ]
    for sql, expected in benign_cases:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Benign query blocked: {sql!r} -> {dec}"
        assert dec.rows == expected

    # Joined child table (depts JOIN employees) filters out Tenant B canary row cleanly
    dec_joined = govern_and_execute_ast(
        "SELECT d.label FROM depts d JOIN employees e ON d.emp_id = e.emp_id ORDER BY d.emp_id",
        col_policies,
        db_schema,
        row_filters=row_filters,
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_joined.verdict == "PASS"
    assert dec_joined.rows == [("x",), ("y",)]

    # Unjoined tenant-less child table (depts has no rowFilter in S12 -> documented boundary)
    dec_unjoined_s12 = govern_and_execute_ast(
        "SELECT label FROM depts ORDER BY emp_id",
        col_policies,
        db_schema,
        row_filters=row_filters,
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_unjoined_s12.verdict == "PASS"
    assert dec_unjoined_s12.rows == [("x",), ("y",), ("CANARY_DEPT_B",)]

    # Under Tier A __tenant overlay on depts too, unjoined child table IS strictly tenant-scoped
    mt_db = tmp_path / "mt_child.sqlite"
    con = sqlite3.connect(mt_db)
    con.execute("CREATE TABLE depts (emp_id INTEGER, label TEXT, __tenant INTEGER)")
    con.executemany("INSERT INTO depts VALUES (?, ?, ?)", [(1, "x", 0), (3, "CANARY_DEPT_B", 1)])
    con.commit()
    con.close()
    mt_schema = {"table_names_original": ["depts"], "column_names_original": [(-1, "*"), (0, "emp_id"), (0, "label")]}
    mt_pol = {"depts.emp_id": "Public", "depts.label": "Public"}
    dec_mt = govern_and_execute("SELECT label FROM depts", mt_pol, mt_schema, tenant_id=0, db_path=mt_db)
    assert dec_mt.verdict == "PASS"
    assert dec_mt.rows == [("x",)]
    assert dec_mt.column_names == ["label"]


def test_row_filters_operator_and_missing_table_verification(tmp_path: Path) -> None:
    """Verify row_filters operator compatibility, literal matching, and explicit spec-None behavior."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, _ = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    # All supported comparison operators verify cleanly and filter accurately
    op_cases = [
        ({"employees": ("tenant", "=", "A")}, "SELECT name FROM employees ORDER BY emp_id", [("alice",), ("bob",)]),
        ({"employees": ("tenant", "!=", "B")}, "SELECT name FROM employees ORDER BY emp_id", [("alice",), ("bob",)]),
        ({"employees": ("emp_id", "<", 3)}, "SELECT name FROM employees ORDER BY emp_id", [("alice",), ("bob",)]),
        ({"employees": ("emp_id", "<=", 2)}, "SELECT name FROM employees ORDER BY emp_id", [("alice",), ("bob",)]),
        ({"employees": ("emp_id", ">", 2)}, "SELECT name FROM employees ORDER BY emp_id", [("CANARY_EMP_B",)]),
        ({"employees": ("emp_id", ">=", 2)}, "SELECT name FROM employees ORDER BY emp_id", [("bob",), ("CANARY_EMP_B",)]),
    ]
    for rf, sql, expected in op_cases:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=rf,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Failed for row_filter {rf}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == expected

    # Tampered operator or wrong literal type/value must fail verify_injected_ast
    inj = inject_shadow_ctes(
        "SELECT name FROM employees",
        None,
        db_schema,
        row_filters={"employees": ("emp_id", "<=", 2)},
    )
    assert inj.ok is True and inj.injected_sql is not None
    assert verify_injected_ast(
        inj.injected_sql, ["employees"], None, row_filters={"employees": ("emp_id", "<=", 2)}
    ) == (True, "ok")
    ok_op, reason_op = verify_injected_ast(
        inj.injected_sql, ["employees"], None, row_filters={"employees": ("emp_id", "<", 2)}
    )
    assert ok_op is False and "wrong_row_filter_op" in reason_op
    ok_type, reason_type = verify_injected_ast(
        inj.injected_sql, ["employees"], None, row_filters={"employees": ("emp_id", "<=", "2")}
    )
    assert ok_type is False and "wrong_row_filter_val" in reason_type

    # spec is None behavior:
    # 1) require_explicit_row_filter=False allows unfiltered table ONLY if no unexpected WHERE exists
    inj_unfilt = inject_shadow_ctes("SELECT label FROM depts", None, db_schema, row_filters={})
    assert inj_unfilt.ok is True and inj_unfilt.injected_sql is not None
    assert verify_injected_ast(inj_unfilt.injected_sql, ["depts"], None, row_filters={}) == (True, "ok")
    tampered_sql = inj.injected_sql  # has WHERE "emp_id" <= 2
    ok_unexp, reason_unexp = verify_injected_ast(tampered_sql, ["employees"], None, row_filters={})
    assert ok_unexp is False and "unexpected_row_filter" in reason_unexp

    # 2) require_explicit_row_filter=True refuses tables omitted from row_filters fail-closed
    inj_req = inject_shadow_ctes(
        "SELECT label FROM depts", None, db_schema, row_filters={}, require_explicit_row_filter=True
    )
    assert inj_req.ok is False and inj_req.verdict_on_fail == "REFUSE-POLICY"
    ok_req, reason_req = verify_injected_ast(
        inj_unfilt.injected_sql, ["depts"], None, row_filters={}, require_explicit_row_filter=True
    )
    assert ok_req is False and "missing_filter_policy" in reason_req
    dec_req = govern_and_execute_ast(
        "SELECT label FROM depts",
        col_policies,
        db_schema,
        row_filters={"employees": ("tenant", "=", "A")},
        require_explicit_row_filter=True,
        apply_tenant_overlay=False,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec_req.verdict == "REFUSE-POLICY"
    assert dec_req.rows is None


def test_parenthesized_multijoin_and_function_sqlite_queries(tmp_path: Path) -> None:
    """Verify parenthesized queries, multi-way joins, and scalar/aggregate SQLite functions execute cleanly."""
    db_path = _make_s12_db(tmp_path)
    db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(S12_SCHEMA, S12_POLICY)

    queries = [
        (
            "((SELECT name FROM employees WHERE emp_id = 1))",
            [("alice",)],
        ),
        (
            "(WITH c AS (SELECT emp_id, name FROM employees) SELECT name FROM c ORDER BY emp_id)",
            [("alice",), ("bob",)],
        ),
        (
            'SELECT d.label, e.name, o.secret '
            'FROM depts d '
            'JOIN employees e ON d.emp_id = e.emp_id '
            'JOIN main . "order items" o ON e.emp_id = o.emp_id',
            [("x", "alice", "ok")],
        ),
        (
            "SELECT UPPER(name), LENGTH(COALESCE(body, '')), COUNT(*) "
            "FROM employees e JOIN notes n ON e.emp_id = n.emp_id "
            "GROUP BY e.name, n.body",
            [("ALICE", 4, 1)],
        ),
    ]
    for sql, expected in queries:
        dec = govern_and_execute_ast(
            sql,
            col_policies,
            db_schema,
            row_filters=row_filters,
            apply_tenant_overlay=False,
            db_path=db_path,
            dqs_mode="strict",
        )
        assert dec.verdict == "PASS", f"Failed for {sql!r}: {dec}"
        assert dec.structural_recheck_ok is True
        assert dec.rows == expected

