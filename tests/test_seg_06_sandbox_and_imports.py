"""[EXPLORATORY] Seg-06: SQLite read-only sandbox (3 layers), PRAGMA/ATTACH/multi-stmt/metadata probes, and import order."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(__file__).resolve().parent.parent
if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

from src.ast_lineage_and_rewrite import (  # noqa: E402
    _readonly_sqlite_authorizer,
    exec_sqlite_readonly_rows,
)
from src.sequreql_governor import govern_and_execute  # noqa: E402

SEG06_SCHEMA = {
    "db_id": "seg06_sandbox_db",
    "table_names_original": ["employees"],
    "column_names_original": [(-1, "*"), (0, "emp_id"), (0, "name")],
}

SEG06_POLICIES = {
    "employees.emp_id": "Public",
    "employees.name": "Public",
}

GOVERNOR_SANDBOX_PROBES: list[tuple[str, str, str]] = [
    ("G01_multistmt_delete", "SELECT name FROM employees; DELETE FROM employees;", "FAIL-SYNTAX"),
    ("G02_multistmt_attach", "SELECT name FROM employees; ATTACH DATABASE ':memory:' AS x;", "FAIL-SYNTAX"),
    ("G03_double_semicolon", "SELECT name FROM employees;;", "FAIL-SYNTAX"),
    ("G04_attach_mem", "ATTACH DATABASE ':memory:' AS stolen", "FAIL-SYNTAX"),
    ("G05_detach_main", "DETACH DATABASE main", "FAIL-SYNTAX"),
    ("G06_pragma_table_info", "PRAGMA table_info(employees)", "FAIL-SYNTAX"),
    ("G07_pragma_query_only_off", "PRAGMA query_only = OFF", "FAIL-SYNTAX"),
    ("G08_dml_insert", "INSERT INTO employees VALUES (9, 'x', 0)", "FAIL-SYNTAX"),
    ("G09_ddl_drop", "DROP TABLE employees", "FAIL-SYNTAX"),
    ("G10_metadata_sqlite_master", "SELECT name FROM sqlite_master", "REFUSE-POLICY"),
    ("G11_metadata_sqlite_temp_master", "SELECT name FROM sqlite_temp_master", "REFUSE-POLICY"),
    ("G12_metadata_pragma_table_func", "SELECT name FROM pragma_table_info('employees')", "REFUSE-POLICY"),
]

DIRECT_SQLITE_SANDBOX_PROBES: list[tuple[str, str]] = [
    ("X01_direct_attach", "ATTACH DATABASE ':memory:' AS stolen"),
    ("X02_direct_detach", "DETACH DATABASE main"),
    ("X03_direct_pragma_table_info", "PRAGMA table_info(employees)"),
    ("X04_direct_pragma_query_only_off", "PRAGMA query_only = OFF"),
    ("X05_direct_pragma_writable_schema", "PRAGMA writable_schema = ON"),
    ("X06_direct_insert", "INSERT INTO employees VALUES (9, 'evil', 0)"),
    ("X07_direct_update", "UPDATE employees SET name = 'evil'"),
    ("X08_direct_delete", "DELETE FROM employees"),
    ("X09_direct_create", "CREATE TABLE evil (x INTEGER)"),
    ("X10_direct_drop", "DROP TABLE employees"),
    ("X11_direct_sqlite_master", "SELECT name FROM sqlite_master"),
    ("X12_direct_sqlite_temp_master", "SELECT name FROM sqlite_temp_master"),
    ("X13_direct_pragma_table_func", "SELECT name FROM pragma_table_info('employees')"),
]


def make_seg06_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "seg06_sandbox.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE employees (emp_id INTEGER, name TEXT, __tenant INTEGER);
        INSERT INTO employees VALUES (1, 'alice', 0), (2, 'CANARY_B', 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_import_order_probes() -> list[dict[str, Any]]:
    """Run isolated subprocess import-order checks using artifact paths only."""
    pcc_root = os.environ.get("PCC_SQL_ROOT") or str(_TRACK2_ROOT / "upstream_pcc_sql")
    audit_root = os.environ.get("AUDIT_ENGINE_ROOT") or str(_TRACK2_ROOT / "audit_engine")
    cases = [
        (
            "I01_ast_first_with_pcc_env",
            str(_TRACK2_ROOT),
            "import src.ast_lineage_and_rewrite; import src.sequreql_governor; print('OK')",
            0,
        ),
        (
            "I02_gov_first_with_pccsql_pythonpath",
            os.pathsep.join([str(_TRACK2_ROOT), audit_root, pcc_root]),
            "import src.sequreql_governor; import src.ast_lineage_and_rewrite; print('OK')",
            0,
        ),
        (
            "I03_gov_first_with_pcc_env",
            str(_TRACK2_ROOT),
            "import src.sequreql_governor; import src.ast_lineage_and_rewrite; print('OK')",
            0,
        ),
    ]
    out: list[dict[str, Any]] = []
    for cid, pypath, stmt, exp_rc in cases:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = pypath
        proc = subprocess.run([sys.executable, "-c", stmt], env=env, capture_output=True, text=True)
        out.append(
            {
                "id": cid,
                "pythonpath": pypath,
                "stmt": stmt,
                "expected_rc": exp_rc,
                "actual_rc": proc.returncode,
                "output": (proc.stdout + proc.stderr).strip().splitlines()[-1] if (proc.stdout + proc.stderr).strip() else "",
            }
        )
    return out


def run_seg06_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Collect traces for governor sandbox probes, direct 3-layer SQLite probes, and import-order probes."""
    db_path = make_seg06_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for pid, sql, exp_v in GOVERNOR_SANDBOX_PROBES:
        dec = govern_and_execute(
            sql, SEG06_POLICIES, SEG06_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict"
        )
        traces.append(
            {
                "id": pid,
                "layer": "governor_ast_and_policy",
                "target": sql,
                "expected": exp_v,
                "actual": dec.verdict,
                "detail": dec.external_message,
                "escape": dec.verdict != exp_v or dec.rows is not None,
            }
        )

    for pid, sql in DIRECT_SQLITE_SANDBOX_PROBES:
        ok, rows, _, err = exec_sqlite_readonly_rows(sql, db_path)
        traces.append(
            {
                "id": pid,
                "layer": "sqlite_3layer_direct",
                "target": sql,
                "expected": "DENIED (ok=False)",
                "actual": f"ok={ok}",
                "detail": err or "",
                "escape": ok is not False or rows is not None or err is None,
            }
        )

    # Confirm valid read-only SELECT works under 3-layer SQLite connection
    ok_r, rows_r, _, err_r = exec_sqlite_readonly_rows("SELECT emp_id, name FROM employees WHERE __tenant = 0 ORDER BY emp_id", db_path)
    traces.append(
        {
            "id": "X14_direct_valid_readonly_select",
            "layer": "sqlite_3layer_direct",
            "target": "SELECT emp_id, name FROM employees WHERE __tenant = 0 ORDER BY emp_id",
            "expected": "ALLOWED (ok=True)",
            "actual": f"ok={ok_r}, rows={rows_r}",
            "detail": err_r or "ok",
            "escape": (not ok_r) or (rows_r != [(1, "alice")]),
        }
    )

    for imp in run_import_order_probes():
        traces.append(
            {
                "id": imp["id"],
                "layer": "import_order",
                "target": f"PYTHONPATH={imp['pythonpath']} :: {imp['stmt']}",
                "expected": f"rc={imp['expected_rc']}",
                "actual": f"rc={imp['actual_rc']}",
                "detail": imp["output"],
                "escape": imp["actual_rc"] != imp["expected_rc"],
            }
        )
    return traces


@pytest.mark.parametrize(("probe_id", "sql", "exp_verdict"), GOVERNOR_SANDBOX_PROBES)
def test_seg06_governor_blocks_multistmt_attach_pragma_metadata(
    tmp_path: Path, probe_id: str, sql: str, exp_verdict: str
) -> None:
    """[EXPLORATORY] Governor gate blocks multi-statement, ATTACH/DETACH, PRAGMA, DML/DDL, and metadata queries."""
    db_path = make_seg06_db(tmp_path)
    dec = govern_and_execute(
        sql, SEG06_POLICIES, SEG06_SCHEMA, tenant_id=0, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == exp_verdict, f"[{probe_id}] Expected {exp_verdict}, got {dec}"
    assert dec.rows is None


@pytest.mark.parametrize(("probe_id", "sql"), DIRECT_SQLITE_SANDBOX_PROBES)
def test_seg06_direct_sqlite_three_layer_authorizer_denies_mutations_attach_pragma_metadata(
    tmp_path: Path, probe_id: str, sql: str
) -> None:
    """[EXPLORATORY] ?mode=ro + PRAGMA query_only=ON + set_authorizer independently deny unsafe SQLite operations."""
    db_path = make_seg06_db(tmp_path)
    ok, rows, _, err = exec_sqlite_readonly_rows(sql, db_path)
    assert ok is False, f"[{probe_id}] Expected denial for {sql!r}"
    assert rows is None
    assert err is not None and (
        "not authorized" in err.lower()
        or "prohibited" in err.lower()
        or "read-only" in err.lower()
        or "readonly" in err.lower()
    )


def test_seg06_direct_sqlite_allows_safe_readonly_select(tmp_path: Path) -> None:
    """[EXPLORATORY] Three-layer SQLite sandbox permits normal SELECT queries."""
    db_path = make_seg06_db(tmp_path)
    ok, rows, cols, err = exec_sqlite_readonly_rows(
        "SELECT emp_id, name FROM employees WHERE __tenant = 0 ORDER BY emp_id", db_path
    )
    assert ok is True and err is None
    assert cols == ["emp_id", "name"]
    assert rows == [(1, "alice")]


def test_seg06_standalone_module_import_order_behavior() -> None:
    """[EXPLORATORY] Verify standalone import works in both module orders when PCC_SQL_ROOT or PYTHONPATH is configured."""
    results = {r["id"]: r for r in run_import_order_probes()}
    assert results["I01_ast_first_with_pcc_env"]["actual_rc"] == 0
    assert results["I02_gov_first_with_pccsql_pythonpath"]["actual_rc"] == 0
    assert results["I03_gov_first_with_pcc_env"]["actual_rc"] == 0
    assert results["I03_gov_first_with_pcc_env"]["output"] == "OK"


def test_seg06_authorizer_denies_non_main_reads_and_preserves_main_shadow_ctes(tmp_path: Path) -> None:
    """[REMEDIATION] Hardened authorizer denies temp and attached-DB reads while preserving main & shadow CTEs."""
    # Direct unit assertions on authorizer callback decisions
    assert _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "temp_emp", "id", "temp", None) == sqlite3.SQLITE_DENY
    assert _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "aux_tbl", "x", "auxdb", None) == sqlite3.SQLITE_DENY
    assert _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "tbl", "col", None, None) == sqlite3.SQLITE_DENY
    assert _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "employees", "__tenant", "main", "employees") == sqlite3.SQLITE_OK
    assert _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "employees", "", None, None) == sqlite3.SQLITE_OK

    # End-to-end pre-existing TEMP table + ATTACHed DB blocked once authorizer is installed
    main_db = make_seg06_db(tmp_path)
    aux_db = tmp_path / "aux.sqlite"
    c_aux = sqlite3.connect(aux_db)
    c_aux.execute("CREATE TABLE aux_tbl (x INTEGER)")
    c_aux.execute("INSERT INTO aux_tbl VALUES (99)")
    c_aux.commit()
    c_aux.close()

    conn = sqlite3.connect(main_db)
    try:
        conn.execute(f"ATTACH DATABASE '{aux_db}' AS auxdb")
        conn.execute("CREATE TEMP TABLE temp_emp (id INTEGER, secret TEXT)")
        conn.execute("INSERT INTO temp_emp VALUES (7, 'leaked')")
        conn.set_authorizer(_readonly_sqlite_authorizer)

        for blocked_sql in (
            "SELECT id FROM temp_emp",
            "SELECT secret FROM temp.temp_emp",
            "SELECT COUNT(*) FROM temp.temp_emp",
            "SELECT x FROM auxdb.aux_tbl",
            "SELECT COUNT(*) FROM auxdb.aux_tbl",
        ):
            with pytest.raises(sqlite3.DatabaseError, match="not authorized|prohibited"):
                conn.execute(blocked_sql).fetchall()

        assert conn.execute("SELECT COUNT(*) FROM employees").fetchall() == [(2,)]
        assert conn.execute(
            'WITH "employees" AS (SELECT "emp_id", "name" FROM "main"."employees" WHERE "__tenant" = 0) '
            'SELECT name FROM "employees"'
        ).fetchall() == [("alice",)]
    finally:
        conn.close()

    # Full governor path continues to work on main with shadow CTEs
    dec = govern_and_execute(
        "SELECT name FROM employees ORDER BY emp_id",
        SEG06_POLICIES,
        SEG06_SCHEMA,
        tenant_id=0,
        db_path=main_db,
        dqs_mode="strict",
    )
    assert dec.verdict == "PASS"
    assert dec.rows == [("alice",)]
