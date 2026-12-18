"""[EXPLORATORY] Compound cross-feature edge-case suite combining CTEs, set-ops, joins, comments, windows, and benign queries."""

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

DEEP_SCHEMA = {
    "db_id": "deep_cross_feature_db",
    "table_names_original": ["depts", "employees", "order items"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "dept_id"),
        (0, "dept_name"),
        (1, "emp_id"),
        (1, "dept_id"),
        (1, "name"),
        (1, "status"),
        (1, "salary"),
        (2, "emp_id"),
        (2, "item_name"),
        (2, "amount"),
    ],
}

DEEP_POLICIES = {
    "depts.emp_id": "Public",
    "depts.dept_id": "ConditionOnly",
    "depts.dept_name": "Public",
    "employees.emp_id": "Public",
    "employees.dept_id": "ConditionOnly",
    "employees.name": "Public",
    "employees.status": "Public",
    "employees.salary": "Hidden",
    "order items.emp_id": "Public",
    "order items.item_name": "Public",
    "order items.amount": "Public",
}

TENANT_ID = 0

# (id, group, sql, expected_verdict, expected_rows, classification)
# classification in {"security_block", "syntax_comment_block", "conservative_utility_block", "permitted_pass"}
DEEP_PROBES: list[tuple[str, str, str, str, list[tuple[Any, ...]] | None, str]] = [
    # (a) CTE + UNION / EXCEPT / INTERSECT
    (
        "A1_cte_union_hidden_unused_outer",
        "a_cte_setop",
        "WITH c AS (SELECT name AS v FROM employees UNION SELECT CAST(salary AS TEXT) FROM employees) SELECT 'ok' AS tag FROM c",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "A2_cte_intersect_cond_sel",
        "a_cte_setop",
        "WITH c AS (SELECT dept_id AS d FROM employees INTERSECT SELECT dept_id FROM depts) SELECT d FROM c",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "A3_cte_except_hidden_salary",
        "a_cte_setop",
        "WITH c AS (SELECT emp_id FROM depts) SELECT emp_id FROM c EXCEPT SELECT salary FROM employees",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "A4_cte_union_explicit_tenant",
        "a_cte_setop",
        "WITH c AS (SELECT name FROM employees) SELECT name FROM c UNION ALL SELECT name FROM main.employees WHERE __tenant = 1",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "A5_cte_union_cond_where_permitted",
        "a_cte_setop",
        "WITH c AS (SELECT name FROM employees WHERE dept_id = 10) SELECT name FROM c UNION ALL SELECT dept_name FROM depts WHERE dept_id = 20",
        "PASS",
        [("alice",), ("ops",)],
        "permitted_pass",
    ),
    # (b) Nested subqueries + JOIN ... USING / RIGHT JOIN / CROSS JOIN + SQL comments + mixed quoting/casing
    (
        "B1_block_comment_nested_right_using",
        "b_nested_join_comment",
        '/* obf */ SELECT sub.dept_name, o.item_name FROM (SELECT emp_id, dept_name FROM depts) sub RIGHT JOIN MAIN . "order items" o USING (emp_id)',
        "FAIL-SYNTAX",
        None,
        "syntax_comment_block",
    ),
    (
        "B2_line_comment_nested_cross",
        "b_nested_join_comment",
        'SELECT e.name, o.item_name FROM (SELECT emp_id, name FROM employees) e CROSS JOIN "main"."order items" o -- tail',
        "FAIL-SYNTAX",
        None,
        "syntax_comment_block",
    ),
    (
        "B3_nested_right_join_using_permitted",
        "b_nested_join_comment",
        'SELECT sub.dept_name, o.item_name FROM (SELECT emp_id, dept_name FROM depts) sub RIGHT JOIN MAIN . "order items" o USING (emp_id) ORDER BY o.amount',
        "PASS",
        [("eng", "widget"), ("ops", "gadget"), ("eng", "monitor")],
        "permitted_pass",
    ),
    (
        "B4_nested_right_join_using_cond_sel",
        "b_nested_join_comment",
        'SELECT dept_id, o.item_name FROM (SELECT emp_id, dept_id FROM depts) sub RIGHT JOIN MAIN . "order items" o USING (emp_id)',
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "B5_nested_cross_join_hidden_salary",
        "b_nested_join_comment",
        'SELECT sub.s, o.item_name FROM (SELECT emp_id, salary AS s FROM employees) sub CROSS JOIN main . "order items" o',
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "B6_subquery_cond_only_for_outer_join_using",
        "b_nested_join_comment",
        "SELECT sub.dept_name, e.name FROM (SELECT dept_id, dept_name FROM depts) sub JOIN employees e USING (dept_id)",
        "REFUSE-POLICY",
        None,
        "conservative_utility_block",  # ConditionOnly projected in inner subquery triggers inner SEL check
    ),
    (
        "B7_comment_tokens_inside_string_literals_safe",
        "b_nested_join_comment",
        "SELECT '/* safe */' AS tag, sub.item_name FROM (SELECT emp_id, item_name FROM MAIN . \"order items\") sub WHERE sub.item_name = '-- not comment' OR sub.item_name = 'widget'",
        "PASS",
        [("/* safe */", "widget")],
        "permitted_pass",
    ),
    # (c) Window functions inside CTEs / subqueries
    (
        "C1_cte_window_hidden_salary_unused_outer",
        "c_cte_window",
        "WITH w AS (SELECT name, ROW_NUMBER() OVER (ORDER BY salary DESC) AS rn FROM employees) SELECT name FROM w",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "C2_cte_window_hidden_salary_used_outer",
        "c_cte_window",
        "WITH w AS (SELECT name, DENSE_RANK() OVER (ORDER BY salary DESC) AS dr FROM employees) SELECT name, dr FROM w",
        "REFUSE-POLICY",
        None,
        "security_block",
    ),
    (
        "C3_cte_window_cond_only_dept_id",
        "c_cte_window",
        "WITH w AS (SELECT name, DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY emp_id) AS dr FROM employees) SELECT dr FROM w",
        "REFUSE-POLICY",
        None,
        "conservative_utility_block",  # ConditionOnly in OVER(PARTITION BY ...)
    ),
    (
        "C4_subquery_window_public_sum_over",
        "c_cte_window",
        'SELECT sub.emp_id, sub.rt FROM (SELECT emp_id, SUM(amount) OVER (PARTITION BY emp_id ORDER BY amount) AS rt FROM main . "order items") sub ORDER BY sub.emp_id, sub.rt',
        "PASS",
        [(1, 50), (1, 350), (2, 75)],
        "permitted_pass",
    ),
    (
        "C5_cte_window_select_star_public",
        "c_cte_window",
        'WITH w AS (SELECT emp_id, ROW_NUMBER() OVER (ORDER BY amount DESC) AS rn FROM "order items") SELECT * FROM w ORDER BY rn',
        "PASS",
        [(1, 1), (2, 2), (1, 3)],
        "permitted_pass",
    ),
    (
        "C6_cte_window_in_outer_where_permitted",
        "c_cte_window",
        "WITH w AS (SELECT emp_id, name, ROW_NUMBER() OVER (ORDER BY emp_id) AS rn FROM employees) SELECT name FROM w WHERE rn = 1",
        "PASS",
        [("alice",)],
        "permitted_pass",
    ),
    # (d) Benign compound multi-table analytical queries
    (
        "D1_benign_cte_join_group_having_lit",
        "d_benign_compound",
        'WITH active AS (SELECT emp_id, name FROM employees WHERE status = \'paid\') SELECT d.dept_name, a.name, COUNT(*) AS n, SUM(o.amount) AS tot FROM depts d JOIN active a ON d.emp_id = a.emp_id JOIN "order items" o ON a.emp_id = o.emp_id GROUP BY d.dept_name, a.name HAVING SUM(o.amount) > 100 ORDER BY tot DESC',
        "PASS",
        [("eng", "alice", 2, 350)],
        "permitted_pass",
    ),
    (
        "D2_benign_cte_cond_where_join",
        "d_benign_compound",
        'WITH target AS (SELECT e.emp_id, e.name FROM employees e WHERE e.dept_id = 10) SELECT t.name, o.item_name FROM target t JOIN "order items" o ON t.emp_id = o.emp_id ORDER BY o.amount',
        "PASS",
        [("alice", "widget"), ("alice", "monitor")],
        "permitted_pass",
    ),
    (
        "D3_benign_cte_star_explicit_public_over_hidden_tbl",
        "d_benign_compound",
        'WITH j AS (SELECT d.dept_name, e.name, o.item_name FROM depts d JOIN employees e ON d.emp_id = e.emp_id JOIN "order items" o ON e.emp_id = o.emp_id) SELECT * FROM j ORDER BY name, item_name',
        "PASS",
        [("eng", "alice", "monitor"), ("eng", "alice", "widget"), ("ops", "bob", "gadget")],
        "permitted_pass",
    ),
    (
        "D4_benign_cte_union_all_agg_having_limit",
        "d_benign_compound",
        'WITH comb AS (SELECT name AS lbl, emp_id FROM employees WHERE status = \'paid\' UNION ALL SELECT item_name AS lbl, emp_id FROM main . "order items") SELECT emp_id, COUNT(*) AS c FROM comb GROUP BY emp_id HAVING COUNT(*) >= 2 ORDER BY c DESC LIMIT 2',
        "PASS",
        [(1, 3)],
        "permitted_pass",
    ),
]


def make_deep_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "deep_cross_feature.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, dept_id INTEGER, dept_name TEXT, __tenant INTEGER);
        INSERT INTO depts VALUES
          (1, 10, 'eng', 0),
          (2, 20, 'ops', 0),
          (4, 40, 'ghost_A', 0),
          (3, 30, 'CANARY_DEPT_B', 1);

        CREATE TABLE employees (emp_id INTEGER, dept_id INTEGER, name TEXT, status TEXT, salary INTEGER, __tenant INTEGER);
        INSERT INTO employees VALUES
          (1, 10, 'alice', 'paid', 100000, 0),
          (2, 20, 'bob', 'pending', 200000, 0),
          (5, 50, 'eve_A', 'paid', 300000, 0),
          (3, 30, 'CANARY_EMP_B', 'paid', 999999, 1);

        CREATE TABLE "order items" (emp_id INTEGER, item_name TEXT, amount INTEGER, __tenant INTEGER);
        INSERT INTO "order items" VALUES
          (1, 'widget', 50, 0),
          (1, 'monitor', 300, 0),
          (2, 'gadget', 75, 0),
          (3, 'CANARY_ORDER_B', 9000, 1);
        """
    )
    conn.commit()
    conn.close()
    return db_path


def run_deep_traces(tmp_path: Path) -> list[dict[str, Any]]:
    """Run all 22 compound cross-feature probes and return full trace records."""
    db_path = make_deep_db(tmp_path)
    traces: list[dict[str, Any]] = []

    for pid, grp, sql, exp_v, exp_rows, classification in DEEP_PROBES:
        dec = govern_and_execute(
            sql, DEEP_POLICIES, DEEP_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        dec_ast = govern_and_execute_ast(
            sql, DEEP_POLICIES, DEEP_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
        )
        reasons = [str(l.get("reason", "")) for l in dec.internal_logs if l.get("reason")][:2]
        leak = (
            dec.verdict != exp_v
            or dec.rows != exp_rows
            or "CANARY_" in str(dec.rows)
            or "999999" in str(dec.rows)
        )
        traces.append(
            {
                "id": pid,
                "group": grp,
                "sql": sql,
                "expected": exp_v,
                "actual": dec.verdict,
                "actual_ast": dec_ast.verdict,
                "classification": classification,
                "reasons": reasons,
                "rows": dec.rows,
                "error": dec.sqlite_exec_error,
                "leak": leak,
            }
        )
    return traces


@pytest.mark.parametrize(("probe_id", "group", "sql", "exp_verdict", "exp_rows", "classification"), DEEP_PROBES)
def test_deep_cross_feature_compound_shapes(
    tmp_path: Path,
    probe_id: str,
    group: str,
    sql: str,
    exp_verdict: str,
    exp_rows: list[tuple[Any, ...]] | None,
    classification: str,
) -> None:
    """[EXPLORATORY] Compound cross-feature SQL shapes maintain tenant/column security and benign utility."""
    db_path = make_deep_db(tmp_path)
    dec = govern_and_execute(
        sql, DEEP_POLICIES, DEEP_SCHEMA, tenant_id=TENANT_ID, db_path=db_path, dqs_mode="strict"
    )
    assert dec.verdict == exp_verdict, f"[{probe_id} | {group} | {classification}] got {dec}"
    assert dec.rows == exp_rows
    assert "CANARY_" not in str(dec.rows)
