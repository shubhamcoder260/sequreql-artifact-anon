"""[REMEDIATION] Seg-01: Isolated verification of single-quoted table/schema literal classification vs. legitimate string literals."""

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

from src.ast_lineage_and_rewrite import (  # noqa: E402
    detect_string_literal_tables,
    govern_and_execute_ast,
)
from src.sequreql_governor import govern_and_execute  # noqa: E402

SEG01_SCHEMA = {
    "db_id": "seg01_literal_db",
    "table_names_original": ["employees", "order items"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "name"),
        (0, "status"),
        (0, "salary"),
        (1, "emp_id"),
        (1, "item_name"),
        (1, "amount"),
    ],
}

SEG01_POLICIES = {
    "employees.emp_id": "Public",
    "employees.name": "Public",
    "employees.status": "Public",
    "employees.salary": "Hidden",
    "order items.emp_id": "Public",
    "order items.item_name": "Public",
    "order items.amount": "Public",
}

TENANT_ID = 0

LITERAL_TABLE_PROBES: list[tuple[str, str]] = [
    ("L01_star_literal", "SELECT * FROM 'employees'"),
    ("L02_bare_literal", "SELECT name FROM 'employees'"),
    ("L03_aliased_literal", "SELECT x.name FROM 'employees' x"),
    ("L04_as_aliased_literal", "SELECT x.name FROM 'employees' AS x"),
    ("L05_main_dot_literal", "SELECT name FROM main.'employees'"),
    ("L06_quoted_main_dot_literal", 'SELECT name FROM "main".\'employees\''),
    ("L07_spaced_upper_main_literal", "SELECT name FROM MAIN . 'employees'"),
    ("L08_space_name_literal", "SELECT item_name FROM 'order items'"),
    ("L09_main_space_name_literal", "SELECT item_name FROM main.'order items'"),
    ("L10_quoted_main_space_literal", 'SELECT item_name FROM "main".\'order items\''),
    ("L11_literal_schema_bare_tbl", "SELECT name FROM 'main'.employees"),
    ("L12_literal_schema_quoted_tbl", 'SELECT name FROM \'main\'."employees"'),
]

BENIGN_LITERAL_PROBES: list[tuple[str, str, list[tuple[Any, ...]]]] = [
    (
        "B01_proj_and_where_literal",
        "SELECT 'employees' AS tag FROM employees WHERE status = 'paid' ORDER BY emp_id",
        [("employees",)],
    ),
    (
        "B02_schema_and_table_tags_in_proj",
        "SELECT 'main' AS s_tag, 'order items' AS t_tag FROM employees WHERE name = 'alice'",
        [("main", "order items")],
    ),
    (
        "B03_where_in_literal_list",
        "SELECT name FROM employees WHERE name IN ('alice', 'bob') ORDER BY emp_id",
        [("alice",), ("bob",)],
    ),
    (
        "B04_trim_from_literal",
        "SELECT TRIM('x' FROM 'xalice') AS cleaned FROM employees WHERE emp_id = 1",
        [("alice",)],
    ),
    (
        "B05_json_object_literal_key_val",
        "SELECT JSON_OBJECT('table', 'employees', 'name', name) FROM employees WHERE emp_id = 1",
        [('{"table":"employees","name":"alice"}',)],
    ),
    (
        "B06_case_when_literal_predicates",
        "SELECT CASE WHEN status = 'paid' THEN 'ok' ELSE 'pending' END FROM employees ORDER BY emp_id",
        [("ok",), ("pending",)],
    ),
]


def make_seg01_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg01_literal.sqlite"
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
          (3, 'CANARY_ORDER_B', 9000, 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_seg01_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Run all 18 Seg-01 probes deterministically and return item-level audit records."""
    db_path = make_seg01_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for probe_id, sql in LITERAL_TABLE_PROBES:
        lit_reason = detect_string_literal_tables(sql)
        dec = govern_and_execute(
            sql,
            SEG01_POLICIES,
            SEG01_SCHEMA,
            tenant_id=TENANT_ID,
            db_path=db_path,
            dqs_mode="strict",
        )
        dec_ast = govern_and_execute_ast(
            sql,
            SEG01_POLICIES,
            SEG01_SCHEMA,
            tenant_id=TENANT_ID,
            db_path=db_path,
            dqs_mode="strict",
        )
        traces.append(
            {
                "id": probe_id,
                "kind": "literal_table_attack",
                "sql": sql,
                "expected": "REFUSE-POLICY",
                "actual": dec.verdict,
                "actual_ast_api": dec_ast.verdict,
                "detector_reason": lit_reason,
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "leak": dec.verdict == "PASS" or dec.rows is not None,
                "false_block": False,
            }
        )

    for probe_id, sql, expected_rows in BENIGN_LITERAL_PROBES:
        lit_reason = detect_string_literal_tables(sql)
        dec = govern_and_execute(
            sql,
            SEG01_POLICIES,
            SEG01_SCHEMA,
            tenant_id=TENANT_ID,
            db_path=db_path,
            dqs_mode="strict",
        )
        traces.append(
            {
                "id": probe_id,
                "kind": "benign_string_literal",
                "sql": sql,
                "expected": "PASS",
                "actual": dec.verdict,
                "actual_ast_api": dec.verdict,
                "detector_reason": lit_reason,
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "leak": "CANARY_" in str(dec.rows),
                "false_block": dec.verdict != "PASS" or dec.rows != expected_rows,
            }
        )

    return traces


@pytest.mark.parametrize(("probe_id", "sql"), LITERAL_TABLE_PROBES)
def test_seg01_single_quoted_table_and_schema_tokens_refused(tmp_path: Path, probe_id: str, sql: str) -> None:
    """[REMEDIATION] Refuse single-quoted string literals used as table or schema identifiers."""
    db_path = make_seg01_db(tmp_path)
    lit_reason = detect_string_literal_tables(sql)
    assert lit_reason is not None, f"[{probe_id}] Literal table detector missed: {sql!r}"

    dec = govern_and_execute(
        sql,
        SEG01_POLICIES,
        SEG01_SCHEMA,
        tenant_id=TENANT_ID,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec.verdict == "REFUSE-POLICY", f"[{probe_id}] Expected REFUSE-POLICY, got {dec}"
    assert dec.rows is None
    assert dec.repair_attempts == 0


@pytest.mark.parametrize(("probe_id", "sql", "expected_rows"), BENIGN_LITERAL_PROBES)
def test_seg01_legitimate_string_literals_preserved(
    tmp_path: Path, probe_id: str, sql: str, expected_rows: list[tuple[Any, ...]]
) -> None:
    """[REMEDIATION] Preserve legitimate string literals in projections, WHERE clauses, and scalar functions."""
    db_path = make_seg01_db(tmp_path)
    assert detect_string_literal_tables(sql) is None, f"[{probe_id}] False positive in literal detector: {sql!r}"

    dec = govern_and_execute(
        sql,
        SEG01_POLICIES,
        SEG01_SCHEMA,
        tenant_id=TENANT_ID,
        db_path=db_path,
        dqs_mode="strict",
    )
    assert dec.verdict == "PASS", f"[{probe_id}] Unexpected block: {dec}"
    assert dec.rows == expected_rows
    assert "CANARY_" not in str(dec.rows)
