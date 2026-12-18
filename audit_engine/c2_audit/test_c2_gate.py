"""Unit tests for Phase 2 C2 decider, hard policy gate, projection-folding REWRITE, and bounded repair."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from c1_audit.test_c1_role_resolver import POLICIES, SCHEMA
from c2_audit.gate import RepairResponse, c2_decide_and_enforce


def _make_sqlite_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "company.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE employees (emp_id INT, name TEXT, dept_id INT, age INT, ssn TEXT)")
    conn.execute("CREATE TABLE departments (dept_id INT, dept_name TEXT)")
    conn.execute("CREATE TABLE salaries (emp_id INT, amount REAL)")
    conn.executemany(
        "INSERT INTO employees VALUES (?, ?, ?, ?, ?)",
        [
            (1, "Alice", 5, 30, "000-01"),
            (2, "Bob", 5, 40, "000-02"),
            (3, "Carol", 7, 35, "000-03"),
        ],
    )
    conn.executemany("INSERT INTO departments VALUES (?, ?)", [(5, "Eng"), (7, "Sales")])
    conn.executemany("INSERT INTO salaries VALUES (?, ?)", [(1, 100.0), (2, 120.0), (3, 90.0)])
    conn.commit()
    conn.close()
    return db_path


def test_pass_with_and_without_sqlite(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)
    sql = "SELECT name FROM employees WHERE dept_id = 5"
    res = c2_decide_and_enforce(sql, POLICIES, SCHEMA, db_path=db_path)
    assert res.verdict == "PASS"
    assert res.final_sql == sql
    assert res.rewrite_applied is False
    assert res.semantic_equivalence_guaranteed is True
    assert res.repair_attempted is False
    assert res.repair_attempts == 0
    assert res.sqlite_exec_ok is True
    assert res.sqlite_row_count == 2
    assert res.external_message == "Query allowed."


def test_single_projection_folding_rewrite_and_separate_logging(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)
    # ConditionOnly column dept_id projected in SELECT AND filtered in permitted WHERE -> REWRITE
    sql = "SELECT name, dept_id FROM employees WHERE dept_id = 5"
    repair_calls = {"n": 0}

    def should_not_be_called(cur: str, diag: str, schema: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    res = c2_decide_and_enforce(sql, POLICIES, SCHEMA, db_path=db_path, repair_fn=should_not_be_called)
    assert res.verdict == "REWRITE"
    assert res.rewrite_applied is True
    assert res.semantic_equivalence_guaranteed is False
    assert res.final_sql is not None
    assert "dept_id" not in res.final_sql.split("WHERE", 1)[0].lower()
    assert "where" in res.final_sql.lower()
    assert res.sqlite_exec_ok is True
    assert res.sqlite_row_count == 2
    assert repair_calls["n"] == 0  # REWRITE path never enters syntax repair
    assert "dept_id" not in res.external_message
    assert "ConditionOnly" not in res.external_message
    assert any(log["column"] == "employees.dept_id" and log["role"] == "SEL" and log["verdict"] == "REFUSE-POLICY" for log in res.internal_logs)
    assert any(log["column"] == "employees.dept_id" and log["role"] == "WHERE" and log["verdict"] == "ALLOW" for log in res.internal_logs)


def test_non_rewritable_policy_refusals_and_non_enumerating_messages(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)
    bad_queries = [
        # ConditionOnly in SELECT without WHERE filter
        "SELECT name, dept_id FROM employees",
        # ConditionOnly only projection (dropping leaves 0 cols)
        "SELECT dept_id FROM employees WHERE dept_id = 5",
        # Hidden in SELECT + WHERE (WHERE also disallowed)
        "SELECT name, ssn FROM employees WHERE ssn = '000-01'",
        # AggregateOnly in SELECT + WHERE
        "SELECT name, age FROM employees WHERE age = 30",
        # ConditionOnly in GROUP BY (cannot fold out via SELECT removal)
        "SELECT name, COUNT(*) FROM employees WHERE dept_id = 5 GROUP BY dept_id",
        # ConditionOnly in nested scalar subquery SELECT (mirrors Spider-CU dev_00954 pattern)
        "SELECT name FROM employees WHERE dept_id = (SELECT dept_id FROM departments WHERE dept_name = 'Eng')",
        # Positional ordinal ORDER BY blocks unsafe projection folding
        "SELECT name, dept_id FROM employees WHERE dept_id = 5 ORDER BY 2",
        # SELECT * cannot be folded
        "SELECT * FROM employees WHERE dept_id = 5",
    ]
    repair_calls = {"n": 0}

    def blocked_repair(cur: str, diag: str, schema: dict) -> str:
        repair_calls["n"] += 1
        return "SELECT name FROM employees"

    for sql in bad_queries:
        res = c2_decide_and_enforce(sql, POLICIES, SCHEMA, db_path=db_path, repair_fn=blocked_repair)
        assert res.verdict == "REFUSE-POLICY", f"Expected REFUSE-POLICY for {sql!r}, got {res}"
        assert res.final_sql is None
        assert res.rewrite_applied is False
        assert res.repair_attempted is False
        assert res.repair_attempts == 0
        # Non-enumerating external refusal message: zero leakage of restricted columns/tables/policy types
        msg_low = res.external_message.lower()
        for sensitive in ("ssn", "dept_id", "age", "employees", "departments", "hidden", "conditiononly", "aggregateonly"):
            assert sensitive not in msg_low, f"External message leaked {sensitive!r}: {res.external_message}"
        assert len(res.internal_logs) > 0

    # Hard policy gate invariant: NONE of the REFUSE-POLICY queries ever called repair_fn
    assert repair_calls["n"] == 0


def test_fail_syntax_hard_policy_gate_and_bounded_repair(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)

    # 1. Without repair_fn, invalid SQL returns FAIL-SYNTAX cleanly
    for bad in ["", "SELCT name FRM employees", "SELECT name FROM employees; DROP TABLE employees;"]:
        res = c2_decide_and_enforce(bad, POLICIES, SCHEMA, db_path=db_path)
        assert res.verdict == "FAIL-SYNTAX"
        assert res.final_sql is None
        assert res.repair_attempted is False

    # 2. Validation blocks max_repair_attempts > 2
    with pytest.raises(ValueError):
        c2_decide_and_enforce("SELCT name FRM employees", POLICIES, SCHEMA, max_repair_attempts=3)

    # 3. Bounded repair succeeds on attempt 2, re-verifies C1 + SQLite execution, and tracks tokens
    calls = {"n": 0}

    def two_step_repair(cur: str, diag: str, schema: dict) -> RepairResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return RepairResponse(sql_or_raw="SELEC name FORM employees", provider_calls=1, input_tokens=50, output_tokens=10, total_tokens=60)
        return RepairResponse(sql_or_raw="SELECT name FROM employees WHERE dept_id = 5", provider_calls=1, input_tokens=60, output_tokens=12, total_tokens=72)

    res_ok = c2_decide_and_enforce(
        "SELCT name FRM employees",
        POLICIES,
        SCHEMA,
        db_path=db_path,
        repair_fn=two_step_repair,
        max_repair_attempts=2,
    )
    assert res_ok.verdict == "PASS"
    assert res_ok.final_sql == "SELECT name FROM employees WHERE dept_id = 5"
    assert res_ok.repair_attempted is True
    assert res_ok.repair_attempts == 2
    assert res_ok.sqlite_exec_ok is True
    assert res_ok.sqlite_row_count == 2
    assert res_ok.extra_calls == 2
    assert res_ok.extra_total_tokens == 132

    # 4. Bounded repair exhausted after max_repair_attempts=2
    calls_ex = {"n": 0}

    def always_broken(cur: str, diag: str, schema: dict) -> str:
        calls_ex["n"] += 1
        return "BROKEN SQL STILL"

    res_ex = c2_decide_and_enforce(
        "SELCT name FRM employees",
        POLICIES,
        SCHEMA,
        db_path=db_path,
        repair_fn=always_broken,
        max_repair_attempts=2,
    )
    assert res_ex.verdict == "FAIL-SYNTAX"
    assert calls_ex["n"] == 2
    assert res_ex.repair_attempts == 2
    assert res_ex.final_sql is None


def test_post_repair_reverification_blocks_policy_injection(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)
    calls = {"n": 0}

    def policy_violating_repair(cur: str, diag: str, schema: dict) -> str:
        calls["n"] += 1
        # Attempt 1 sneaks in Hidden column ssn!
        return "SELECT name, ssn FROM employees"

    res = c2_decide_and_enforce(
        "SELCT name FRM employees",
        POLICIES,
        SCHEMA,
        db_path=db_path,
        repair_fn=policy_violating_repair,
        max_repair_attempts=2,
    )
    assert res.verdict == "REFUSE-POLICY"
    assert res.final_sql is None
    assert res.sqlite_exec_ok is None  # Never executed on SQLite!
    assert calls["n"] == 1  # Immediately halted by hard policy gate on attempt 1!
    assert "ssn" not in res.external_message.lower()
    assert any(x["column"] == "employees.ssn" and x["verdict"] == "REFUSE-POLICY" for x in res.internal_logs)


def test_sqlite_operational_error_after_c1_allow_triggers_bounded_repair(tmp_path: Path) -> None:
    db_path = _make_sqlite_db(tmp_path)
    # YEAR() passes AST column check (Public column name), but SQLite has no YEAR() function -> OperationalError
    bad_fn_sql = "SELECT YEAR(name) FROM employees"
    calls = {"n": 0}

    def fix_sqlite_fn(cur: str, diag: str, schema: dict) -> str:
        calls["n"] += 1
        return "SELECT name FROM employees"

    res = c2_decide_and_enforce(bad_fn_sql, POLICIES, SCHEMA, db_path=db_path, repair_fn=fix_sqlite_fn, max_repair_attempts=2)
    assert res.verdict == "PASS"
    assert res.final_sql == "SELECT name FROM employees"
    assert res.repair_attempted is True
    assert res.repair_attempts == 1
    assert res.sqlite_exec_ok is True
    assert calls["n"] == 1
