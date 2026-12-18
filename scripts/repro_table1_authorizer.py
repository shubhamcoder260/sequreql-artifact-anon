"""Verify Table 1 SQLite set_authorizer and sandbox rules across all 7 table rows."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT))

from src.ast_lineage_and_rewrite import _readonly_sqlite_authorizer, exec_sqlite_readonly_rows  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402


def main() -> None:
    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="auth_tbl1_") as tmp_s:
        tmp = Path(tmp_s)
        db_path = tmp / "main.sqlite"
        aux_path = tmp / "aux.sqlite"
        con = sqlite3.connect(db_path)
        con.executescript(
            """
            CREATE TABLE employees (emp_id INTEGER, name TEXT, __tenant INTEGER);
            INSERT INTO employees VALUES (1, 'alice', 0), (2, 'canary_b', 1);
            """
        )
        con.commit()
        con.close()

        c2 = sqlite3.connect(aux_path)
        c2.execute("CREATE TABLE aux_tbl (x INTEGER)")
        c2.execute("INSERT INTO aux_tbl VALUES (99)")
        c2.commit()
        c2.close()

        checks = {
            "row1_select_recursive_allow": (
                _readonly_sqlite_authorizer(sqlite3.SQLITE_SELECT, None, None, None, None) == sqlite3.SQLITE_OK
                and _readonly_sqlite_authorizer(sqlite3.SQLITE_RECURSIVE, None, None, None, None) == sqlite3.SQLITE_OK
            ),
            "row2_sqlite_catalog_deny": (
                not exec_sqlite_readonly_rows("SELECT name FROM sqlite_master", db_path)[0]
                and not exec_sqlite_readonly_rows("SELECT name FROM sqlite_temp_master", db_path)[0]
            ),
            "row3_non_main_or_ungrounded_deny": (
                _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "t", "c", "temp", None) == sqlite3.SQLITE_DENY
                and _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "t", "c", "auxdb", None) == sqlite3.SQLITE_DENY
                and _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "t", "c", None, None) == sqlite3.SQLITE_DENY
            ),
            "row4_main_and_count_star_allow_while_external_tenant_blocked": False,
            "row5_builtins_allow": _readonly_sqlite_authorizer(sqlite3.SQLITE_FUNCTION, None, "COUNT", None, None) == sqlite3.SQLITE_OK,
            "row6_dangerous_functions_deny": all(
                _readonly_sqlite_authorizer(sqlite3.SQLITE_FUNCTION, None, fn, None, None) == sqlite3.SQLITE_DENY
                for fn in ("load_extension", "fts3_tokenizer", "edit", "writefile", "readfile")
            ),
            "row7_dml_ddl_pragma_attach_deny": all(
                not exec_sqlite_readonly_rows(sql, db_path)[0]
                for sql in (
                    "INSERT INTO employees VALUES (3, 'x', 0)",
                    "DROP TABLE employees",
                    "PRAGMA table_info(employees)",
                    f"ATTACH DATABASE '{aux_path}' AS auxdb",
                )
            ),
        }

        # Row 4 check: main shadow CTE allowed + direct governor external __tenant refused
        schema = {
            "db_id": "main",
            "table_names_original": ["employees"],
            "column_names_original": [(-1, "*"), (0, "emp_id"), (0, "name")],
        }
        pol = {"employees.emp_id": "Public", "employees.name": "Public"}
        d_ok = govern_and_execute("SELECT COUNT(*) FROM employees", pol, schema, tenant_id=0, db_path=db_path)
        d_ten = govern_and_execute("SELECT __tenant FROM employees", pol, schema, tenant_id=0, db_path=db_path)
        checks["row4_main_and_count_star_allow_while_external_tenant_blocked"] = (
            _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "employees", "__tenant", "main", "employees") == sqlite3.SQLITE_OK
            and _readonly_sqlite_authorizer(sqlite3.SQLITE_READ, "employees", "", None, None) == sqlite3.SQLITE_OK
            and d_ok.verdict == "PASS"
            and d_ok.rows == [(1,)]
            and d_ten.verdict == "REFUSE-POLICY"
        )

    out = {"all_7_rows_verified": all(checks.values()), "checks": checks}
    (out_dir / "table1_authorizer_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not out["all_7_rows_verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
