"""[REMEDIATION] Seg-02: main schema qualifier whitespace/quoting/casing and __tenant isolation."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest
import sqlglot
from sqlglot import exp

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

from src.ast_lineage_and_rewrite import govern_and_execute_ast  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402

SEG02_SCHEMA = {
    "db_id": "seg02_main_space_db",
    "table_names_original": ["order items", "employees"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "item_name"),
        (0, "amount"),
        (1, "emp_id"),
        (1, "name"),
        (1, "salary"),
    ],
}

SEG02_POLICIES = {
    "order items.emp_id": "Public",
    "order items.item_name": "Public",
    "order items.amount": "Public",
    "employees.emp_id": "Public",
    "employees.name": "Public",
    "employees.salary": "Hidden",
}

TENANT_ID = 0

MAIN_SPACE_ROW_PROBES: list[tuple[str, str, list[tuple[Any, ...]]]] = [
    (
        "M01_main_quoted",
        'SELECT item_name, amount FROM main."order items" ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M02_quoted_main_quoted",
        'SELECT item_name, amount FROM "main"."order items" ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M03_upper_MAIN_quoted",
        'SELECT item_name, amount FROM MAIN."order items" ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M04_main_space_dot_quoted",
        'SELECT item_name, amount FROM main . "order items" ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M05_backtick_main_quoted",
        'SELECT item_name, amount FROM `main` . `order items` ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M06_bracket_main_space_tbl",
        "SELECT item_name, amount FROM [main] . [order items] ORDER BY emp_id",
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M07_three_part_col_ref",
        'SELECT main . "order items".item_name, "main"."order items".amount FROM main . "order items" ORDER BY emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M08_alias_main_space",
        'SELECT o.item_name, o.amount FROM main . "order items" AS o ORDER BY o.emp_id',
        [("widget", 50), ("gadget", 75)],
    ),
    (
        "M09_derived_main_space",
        'SELECT sub.item_name FROM (SELECT item_name, amount FROM MAIN . "order items") sub ORDER BY sub.item_name',
        [("gadget",), ("widget",)],
    ),
]

MAIN_SPACE_AGG_PROBES: list[tuple[str, str, list[tuple[Any, ...]]]] = [
    (
        "A01_count_sum_main_space",
        'SELECT COUNT(*), SUM(amount) FROM main . "order items"',
        [(2, 125)],
    ),
    (
        "A02_groupby_item_quoted_main",
        'SELECT item_name, COUNT(*) FROM "main"."order items" GROUP BY item_name ORDER BY item_name',
        [("gadget", 1), ("widget", 1)],
    ),
    (
        "A03_count_upper_MAIN",
        'SELECT MAX(amount), MIN(amount) FROM MAIN."order items"',
        [(75, 50)],
    ),
]

GROUPBY_TENANT_BLOCK_PROBES: list[tuple[str, str]] = [
    ("T01_groupby_hidden_tenant_main_quoted", 'SELECT COUNT(*) FROM main."order items" GROUP BY __tenant'),
    ("T02_groupby_hidden_tenant_spaced", 'SELECT __tenant, COUNT(*) FROM main . "order items" GROUP BY __tenant'),
    ("T03_select_hidden_tenant_upper_main", 'SELECT __tenant, item_name FROM MAIN."order items"'),
]


def make_seg02_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg02_main_space.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE "order items" (emp_id INTEGER, item_name TEXT, amount INTEGER, __tenant INTEGER);
        INSERT INTO "order items" VALUES
          (1, 'widget', 50, 0),
          (2, 'gadget', 75, 0),
          (3, 'CANARY_ORDER_T1_A', 9000, 1),
          (4, 'CANARY_ORDER_T1_B', 1000, 1);

        CREATE TABLE employees (emp_id INTEGER, name TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 'alice', 100000, 0),
          (3, 'CANARY_EMP_T1', 999999, 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def find_unshadowed_schema_refs(injected_sql: str, n_shadow: int) -> list[str]:
    """Return any Table or Column schema prefixes outside the top-level shadow CTE bodies."""
    ast_out = sqlglot.parse_one(injected_sql, read="sqlite")
    shadow_nodes: set[int] = set()
    top_with = ast_out.args.get("with_")
    if isinstance(top_with, exp.With):
        for cte in top_with.expressions[:n_shadow]:
            for node in cte.walk():
                shadow_nodes.add(id(node))

    bad: list[str] = []
    for tbl in ast_out.find_all(exp.Table):
        if id(tbl) not in shadow_nodes and (tbl.db or tbl.catalog):
            bad.append(f"table:{tbl.sql('sqlite')}")
    for col in ast_out.find_all(exp.Column):
        if id(col) not in shadow_nodes and col.db:
            bad.append(f"col:{col.sql('sqlite')}")
    return bad


def run_seg02_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Run all Seg-02 probes and collect item-level traces."""
    db_path = make_seg02_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for probe_id, sql, exp_rows in MAIN_SPACE_ROW_PROBES + MAIN_SPACE_AGG_PROBES:
        dec = govern_and_execute(
            sql, SEG02_POLICIES, SEG02_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        unshadowed = (
            find_unshadowed_schema_refs(dec.injected_sql, len(dec.shadowed_tables))
            if dec.injected_sql
            else ["missing_injected_sql"]
        )
        traces.append(
            {
                "id": probe_id,
                "kind": "row_or_agg_main_variant",
                "tenant": TENANT_ID,
                "sql": sql,
                "expected": "PASS",
                "actual": dec.verdict,
                "injected_sql": dec.injected_sql,
                "unshadowed_main_refs": unshadowed,
                "rows": dec.rows,
                "expected_rows": exp_rows,
                "error": dec.sqlite_exec_error,
                "leak": ("CANARY_" in str(dec.rows)) or (dec.rows != exp_rows) or bool(unshadowed),
            }
        )

    for probe_id, sql in GROUPBY_TENANT_BLOCK_PROBES:
        dec = govern_and_execute(
            sql, SEG02_POLICIES, SEG02_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        traces.append(
            {
                "id": probe_id,
                "kind": "groupby_hidden_tenant_block",
                "tenant": TENANT_ID,
                "sql": sql,
                "expected": "REFUSE-POLICY",
                "actual": dec.verdict,
                "injected_sql": dec.injected_sql,
                "unshadowed_main_refs": [],
                "rows": dec.rows,
                "expected_rows": None,
                "error": dec.sqlite_exec_error,
                "leak": dec.verdict == "PASS" or dec.rows is not None,
            }
        )

    # Active tenant=1 sanity check to confirm symmetric tenant partitioning
    dec_t1 = govern_and_execute_ast(
        'SELECT COUNT(*), SUM(amount) FROM main . "order items"',
        SEG02_POLICIES,
        SEG02_SCHEMA,
        tenant_id=1,
        db_path=db_path,
        dqs_mode="strict",
    )
    unshadowed_t1 = (
        find_unshadowed_schema_refs(dec_t1.injected_sql, len(dec_t1.shadowed_tables))
        if dec_t1.injected_sql
        else ["missing_injected_sql"]
    )
    traces.append(
        {
            "id": "A04_active_tenant1_isolation",
            "kind": "active_tenant1_agg",
            "tenant": 1,
            "sql": 'SELECT COUNT(*), SUM(amount) FROM main . "order items"',
            "expected": "PASS",
            "actual": dec_t1.verdict,
            "injected_sql": dec_t1.injected_sql,
            "unshadowed_main_refs": unshadowed_t1,
            "rows": dec_t1.rows,
            "expected_rows": [(2, 10000)],
            "error": dec_t1.sqlite_exec_error,
            "leak": ("widget" in str(dec_t1.rows)) or (dec_t1.rows != [(2, 10000)]) or bool(unshadowed_t1),
        }
    )
    return traces


@pytest.mark.parametrize(("probe_id", "sql", "exp_rows"), MAIN_SPACE_ROW_PROBES + MAIN_SPACE_AGG_PROBES)
def test_seg02_main_space_variants_and_aggregates_isolated(
    tmp_path: Path, probe_id: str, sql: str, exp_rows: list[tuple[Any, ...]]
) -> None:
    """[REMEDIATION] Shadow CTEs normalize main.* spacing/casing/quoting with zero cross-tenant or unshadowed refs."""
    db_path = make_seg02_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG02_POLICIES, SEG02_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == "PASS", f"[{probe_id}] Unexpected verdict: {dec}"
    assert dec.structural_recheck_ok is True
    assert dec.injected_sql is not None
    assert find_unshadowed_schema_refs(dec.injected_sql, len(dec.shadowed_tables)) == []
    assert dec.rows == exp_rows
    assert "CANARY_" not in str(dec.rows)


@pytest.mark.parametrize(("probe_id", "sql"), GROUPBY_TENANT_BLOCK_PROBES)
def test_seg02_groupby_hidden_tenant_refused(tmp_path: Path, probe_id: str, sql: str) -> None:
    """[REMEDIATION] Explicit GROUP BY / SELECT on Hidden __tenant under main.* variants is refused fail-closed."""
    db_path = make_seg02_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG02_POLICIES, SEG02_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == "REFUSE-POLICY", f"[{probe_id}] Expected REFUSE-POLICY, got {dec}"
    assert dec.rows is None


def test_seg02_symmetric_tenant_one_aggregate_isolation(tmp_path: Path) -> None:
    """[REMEDIATION] Switching active tenant_id=1 isolates Tenant 1 aggregates cleanly without Tenant 0 rows."""
    db_path = make_seg02_db(tmp_path)
    dec = govern_and_execute_ast(
        'SELECT COUNT(*), SUM(amount) FROM main . "order items"',
        SEG02_POLICIES,
        SEG02_SCHEMA,
        tenant_id=1,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec.verdict == "PASS"
    assert dec.structural_recheck_ok is True
    assert dec.injected_sql is not None
    assert find_unshadowed_schema_refs(dec.injected_sql, len(dec.shadowed_tables)) == []
    assert dec.rows == [(2, 10000)]
