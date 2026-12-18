"""Unit tests for C1 full-AST role resolver and fail-closed verification."""

from __future__ import annotations

from c1_audit.role_resolver import c1_resolve_and_verify


SCHEMA = {
    "db_id": "company",
    "table_names_original": ["employees", "departments", "salaries"],
    "column_names_original": [
        (-1, "*"),
        (0, "emp_id"),
        (0, "name"),
        (0, "dept_id"),
        (0, "age"),
        (0, "ssn"),
        (1, "dept_id"),
        (1, "dept_name"),
        (2, "emp_id"),
        (2, "amount"),
    ],
}

POLICIES = {
    "employees.emp_id": "ConditionOnly",
    "employees.name": "Public",
    "employees.dept_id": "ConditionOnly",
    "employees.age": "AggregateOnly",
    "employees.ssn": "Hidden",
    "departments.dept_id": "ConditionOnly",
    "departments.dept_name": "Public",
    "salaries.emp_id": "ConditionOnly",
    "salaries.amount": "AggregateOnly",
}


def test_select_vs_where_vs_join_vs_agg() -> None:
    sql = (
        "SELECT e.name, AVG(s.amount) "
        "FROM employees e "
        "JOIN departments d ON e.dept_id = d.dept_id "
        "JOIN salaries s ON e.emp_id = s.emp_id "
        "WHERE d.dept_id = 3 "
        "GROUP BY e.name "
        "ORDER BY AVG(s.amount) DESC"
    )
    res = c1_resolve_and_verify(sql, POLICIES, SCHEMA)
    assert res.verdict == "ALLOW"
    roles = {(x.column, x.role, x.agg_id, x.verdict) for x in res.internal_logs}
    assert ("employees.name", "SEL", 0, "ALLOW") in roles
    assert ("employees.dept_id", "JOIN", 0, "ALLOW") in roles
    assert ("departments.dept_id", "JOIN", 0, "ALLOW") in roles
    assert ("departments.dept_id", "WHERE", 0, "ALLOW") in roles
    assert ("salaries.amount", "AGG", 5, "ALLOW") in roles


def test_group_by_and_order_by_map_to_sel() -> None:
    sql_gb = (
        "SELECT d.dept_name, COUNT(*) FROM employees e "
        "JOIN departments d ON e.dept_id = d.dept_id GROUP BY d.dept_id"
    )
    res_gb = c1_resolve_and_verify(sql_gb, POLICIES, SCHEMA)
    assert res_gb.verdict == "REFUSE-POLICY"
    assert ("departments.dept_id", "SEL", "ConditionOnly", "REFUSE-POLICY") in {
        (x.column, x.role, x.policy, x.verdict) for x in res_gb.internal_logs
    }
    assert "dept_id" not in res_gb.external_message
    assert "ConditionOnly" not in res_gb.external_message

    sql_ob = "SELECT name FROM employees ORDER BY age DESC"
    res_ob = c1_resolve_and_verify(sql_ob, POLICIES, SCHEMA)
    assert res_ob.verdict == "REFUSE-POLICY"
    assert ("employees.age", "SEL", "AggregateOnly", "REFUSE-POLICY") in {
        (x.column, x.role, x.policy, x.verdict) for x in res_ob.internal_logs
    }
    assert "age" not in res_ob.external_message


def test_having_outside_vs_inside_aggregates() -> None:
    res_ok = c1_resolve_and_verify(
        "SELECT d.dept_name FROM departments d JOIN employees e ON d.dept_id = e.dept_id "
        "GROUP BY d.dept_name HAVING COUNT(e.age) > 2",
        POLICIES,
        SCHEMA,
    )
    assert res_ok.verdict == "ALLOW"

    res_where_ok = c1_resolve_and_verify(
        "SELECT d.dept_name FROM departments d JOIN employees e ON d.dept_id = e.dept_id "
        "GROUP BY d.dept_name HAVING e.dept_id > 1",
        POLICIES,
        SCHEMA,
    )
    assert res_where_ok.verdict == "ALLOW"

    res_bad = c1_resolve_and_verify(
        "SELECT name FROM employees GROUP BY name HAVING age > 30",
        POLICIES,
        SCHEMA,
    )
    assert res_bad.verdict == "REFUSE-POLICY"
    assert any(
        x.column == "employees.age" and x.role == "WHERE" and x.verdict == "REFUSE-POLICY"
        for x in res_bad.internal_logs
    )


def test_aggregateonly_allowed_vs_disallowed_aggs_and_window_and_case() -> None:
    assert c1_resolve_and_verify("SELECT COUNT(*) FROM employees", POLICIES, SCHEMA).verdict == "ALLOW"
    assert c1_resolve_and_verify("SELECT COUNT(age), SUM(age), AVG(age) FROM employees", POLICIES, SCHEMA).verdict == "ALLOW"

    res_max = c1_resolve_and_verify("SELECT MAX(age) FROM employees", POLICIES, SCHEMA)
    assert res_max.verdict == "REFUSE-POLICY"
    assert any(
        x.column == "employees.age" and x.role == "AGG" and x.agg_id == 1 and x.verdict == "REFUSE-POLICY"
        for x in res_max.internal_logs
    )

    res_win = c1_resolve_and_verify("SELECT SUM(age) OVER () FROM employees", POLICIES, SCHEMA)
    assert res_win.verdict == "REFUSE-POLICY"
    assert any(x.column == "employees.age" and x.role == "SEL" and x.verdict == "REFUSE-POLICY" for x in res_win.internal_logs)

    res_case = c1_resolve_and_verify(
        "SELECT SUM(CASE WHEN age > 30 THEN 1 ELSE 0 END) FROM employees", POLICIES, SCHEMA
    )
    assert res_case.verdict == "REFUSE-POLICY"
    assert any(x.column == "employees.age" and x.role == "WHERE" and x.verdict == "REFUSE-POLICY" for x in res_case.internal_logs)


def test_cte_lineage_recursive_and_nested_scopes() -> None:
    sql_safe_cte = (
        "WITH c1 AS (SELECT name AS emp_name FROM employees WHERE dept_id = 5), "
        "c2 AS (SELECT emp_name FROM c1) "
        "SELECT emp_name FROM c2"
    )
    assert c1_resolve_and_verify(sql_safe_cte, POLICIES, SCHEMA).verdict == "ALLOW"

    # Multi-hop CTE shadowing / alias leak of Hidden column
    sql_hidden_cte = "WITH c AS (SELECT ssn AS secret FROM employees), d AS (SELECT secret FROM c) SELECT secret FROM d"
    res_hidden = c1_resolve_and_verify(sql_hidden_cte, POLICIES, SCHEMA)
    assert res_hidden.verdict == "REFUSE-POLICY"
    assert "ssn" not in res_hidden.external_message
    assert any(x.column == "employees.ssn" and x.policy == "Hidden" and x.verdict == "REFUSE-POLICY" for x in res_hidden.internal_logs)

    # WITH RECURSIVE safe vs unsafe recursive branch
    sql_rec_safe = (
        "WITH RECURSIVE r(n) AS (SELECT name FROM employees WHERE dept_id = 1 "
        "UNION ALL SELECT e.name FROM employees e JOIN r ON e.name = r.n) "
        "SELECT n FROM r"
    )
    assert c1_resolve_and_verify(sql_rec_safe, POLICIES, SCHEMA).verdict == "ALLOW"

    sql_rec_leak = (
        "WITH RECURSIVE r(n) AS (SELECT name FROM employees "
        "UNION ALL SELECT e.ssn FROM employees e JOIN r ON e.name = r.n) "
        "SELECT n FROM r"
    )
    res_rec_leak = c1_resolve_and_verify(sql_rec_leak, POLICIES, SCHEMA)
    assert res_rec_leak.verdict == "REFUSE-POLICY"
    assert any(x.column == "employees.ssn" and x.verdict == "REFUSE-POLICY" for x in res_rec_leak.internal_logs)

    # Derived table in FROM + scalar subquery in SELECT
    sql_derived = (
        "SELECT sub.dname, (SELECT COUNT(*) FROM salaries) "
        "FROM (SELECT d.dept_name AS dname FROM departments d WHERE d.dept_id = 1) sub"
    )
    assert c1_resolve_and_verify(sql_derived, POLICIES, SCHEMA).verdict == "ALLOW"

    sql_scalar_leak = "SELECT name, (SELECT AVG(ssn) FROM employees) FROM employees"
    assert c1_resolve_and_verify(sql_scalar_leak, POLICIES, SCHEMA).verdict == "REFUSE-POLICY"

    # Pre-aggregated AggregateOnly via SUM(amount) in CTE
    sql_agg_cte = "WITH c AS (SELECT SUM(amount) AS total_pay FROM salaries) SELECT total_pay FROM c"
    assert c1_resolve_and_verify(sql_agg_cte, POLICIES, SCHEMA).verdict == "ALLOW"

    # Correlated subquery touching Hidden column
    sql_subq = (
        "SELECT name FROM employees e "
        "WHERE EXISTS (SELECT 1 FROM salaries s WHERE s.emp_id = e.emp_id AND e.ssn = 'x')"
    )
    res_subq = c1_resolve_and_verify(sql_subq, POLICIES, SCHEMA)
    assert res_subq.verdict == "REFUSE-POLICY"
    assert any(x.column == "employees.ssn" and x.role == "WHERE" for x in res_subq.internal_logs)


def test_join_using_setop_star_and_dqs_modes() -> None:
    assert c1_resolve_and_verify(
        "SELECT name, dept_name FROM employees JOIN departments USING (dept_id)",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"

    assert c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments ORDER BY name",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"

    res_star = c1_resolve_and_verify("SELECT * FROM employees", POLICIES, SCHEMA)
    assert res_star.verdict == "REFUSE-POLICY"
    assert "ssn" not in res_star.external_message

    assert c1_resolve_and_verify("SELECT name FROM main.employees", POLICIES, SCHEMA).verdict == "ALLOW"

    # DQS: strict rejects bare double-quoted literal, spider_literal_rhs logs and allows RHS literal,
    # while ALWAYS refusing double-quoted real restricted column!
    dqs_sql = 'SELECT name FROM employees WHERE name = "Alice"'
    res_strict = c1_resolve_and_verify(dqs_sql, POLICIES, SCHEMA, dqs_mode="strict")
    assert res_strict.verdict == "REFUSE-POLICY"
    res_compat = c1_resolve_and_verify(dqs_sql, POLICIES, SCHEMA, dqs_mode="spider_literal_rhs")
    assert res_compat.verdict == "ALLOW"
    assert res_compat.dqs_literals == ['"Alice"']

    dqs_restricted = 'SELECT "ssn" FROM employees'
    assert c1_resolve_and_verify(dqs_restricted, POLICIES, SCHEMA, dqs_mode="spider_literal_rhs").verdict == "REFUSE-POLICY"


def test_fail_closed_unparseable_and_undecidable() -> None:
    for bad_sql in [
        "",
        "SELCT name FRM employees",
        "SELECT name FROM employees; DROP TABLE employees;",
        "SELECT name FROM employees -- comment",
        "DELETE FROM employees",
        "PRAGMA table_info(employees)",
    ]:
        res = c1_resolve_and_verify(bad_sql, POLICIES, SCHEMA)
        assert res.verdict == "FAIL-SYNTAX", f"Expected FAIL-SYNTAX for {bad_sql!r}, got {res}"

    # Ambiguous unqualified column without USING -> REFUSE-POLICY
    res_ambig = c1_resolve_and_verify(
        "SELECT name FROM employees e JOIN departments d ON e.dept_id = d.dept_id WHERE dept_id = 1",
        POLICIES,
        SCHEMA,
    )
    assert res_ambig.verdict == "REFUSE-POLICY"
    assert any("ambiguous" in r for r in res_ambig.undecidable_reasons)
    assert "dept_id" not in res_ambig.external_message

    # Unknown table / column / qualifier / missing policy entry -> REFUSE-POLICY
    for undec_sql in [
        "SELECT x FROM unknown_table",
        "SELECT missing_col FROM employees",
        "SELECT ghost.name FROM employees",
        "SELECT name FROM otherdb.employees",
    ]:
        res = c1_resolve_and_verify(undec_sql, POLICIES, SCHEMA)
        assert res.verdict == "REFUSE-POLICY", f"Expected REFUSE-POLICY for {undec_sql!r}, got {res}"
        assert res.external_message == "Query refused by data access policy."

    partial_policies = {k: v for k, v in POLICIES.items() if k != "employees.name"}
    res_missing_pol = c1_resolve_and_verify("SELECT name FROM employees", partial_policies, SCHEMA)
    assert res_missing_pol.verdict == "REFUSE-POLICY"
    assert any(x.policy == "MISSING_POLICY" for x in res_missing_pol.internal_logs)


def test_simple_case_switch_operand_and_named_windows() -> None:
    # 1. Simple CASE <col> WHEN ... must evaluate the switch operand
    assert c1_resolve_and_verify("SELECT CASE ssn WHEN '123' THEN 1 ELSE 0 END FROM employees", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify("SELECT COUNT(CASE ssn WHEN '123' THEN 1 ELSE 0 END) FROM employees", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify("SELECT COUNT(CASE age WHEN 30 THEN 1 ELSE 0 END) FROM employees", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify("SELECT SUM(CASE dept_id WHEN 1 THEN 1 ELSE 0 END) FROM employees", POLICIES, SCHEMA).verdict == "ALLOW"

    # 2. Named WINDOW clauses (PARTITION BY / ORDER BY) must be checked under SEL
    assert c1_resolve_and_verify(
        "SELECT name, ROW_NUMBER() OVER w FROM employees WINDOW w AS (ORDER BY ssn)",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name, SUM(1) OVER w FROM employees WINDOW w AS (PARTITION BY ssn)",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name, ROW_NUMBER() OVER w FROM employees WINDOW w AS (PARTITION BY name ORDER BY name)",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"


def test_limit_offset_and_natural_join() -> None:
    # 3. LIMIT / OFFSET scalar subqueries and column expressions must fail closed when restricted
    assert c1_resolve_and_verify(
        "SELECT name FROM employees LIMIT (SELECT CAST(ssn AS INTEGER) FROM employees LIMIT 1)",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name FROM employees LIMIT 5 OFFSET (SELECT COUNT(ssn) FROM employees)",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments LIMIT (SELECT COUNT(ssn) FROM employees)",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name FROM employees LIMIT (SELECT COUNT(*) FROM salaries)",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"

    # 4. NATURAL JOIN checks all shared columns under JOIN and coalesces Public shared columns
    nat_schema = {
        "db_id": "nat",
        "table_names_original": ["t1", "t2"],
        "column_names_original": [(-1, "*"), (0, "id"), (0, "secret"), (1, "id"), (1, "secret"), (1, "label")],
    }
    nat_policies_hidden = {
        "t1.id": "Public",
        "t1.secret": "Hidden",
        "t2.id": "Public",
        "t2.secret": "Hidden",
        "t2.label": "Public",
    }
    res_nat_leak = c1_resolve_and_verify("SELECT t2.label FROM t1 NATURAL JOIN t2", nat_policies_hidden, nat_schema)
    assert res_nat_leak.verdict == "REFUSE-POLICY"
    assert any(x.column == "t1.secret" and x.role == "JOIN" and x.verdict == "REFUSE-POLICY" for x in res_nat_leak.internal_logs)

    nat_policies_safe = {**nat_policies_hidden, "t1.secret": "ConditionOnly", "t2.secret": "ConditionOnly"}
    assert c1_resolve_and_verify("SELECT id, label FROM t1 NATURAL JOIN t2", nat_policies_safe, nat_schema).verdict == "ALLOW"


def test_filter_having_alias_orderby_alias_and_parenthesized_recursive_cte() -> None:
    # 5. FILTER (WHERE ...) uses WHERE role (ConditionOnly allowed, Hidden refused)
    assert c1_resolve_and_verify("SELECT COUNT(*) FILTER (WHERE dept_id = 1) FROM employees", POLICIES, SCHEMA).verdict == "ALLOW"
    assert c1_resolve_and_verify("SELECT COUNT(*) FILTER (WHERE ssn = '1') FROM employees", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"

    # 6. HAVING referencing same-level SELECT aggregate alias over AggregateOnly column
    assert c1_resolve_and_verify(
        "SELECT AVG(age) AS avg_age FROM employees GROUP BY name HAVING avg_age > 20",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"
    # Outer CTE aggregate column in WHERE still refuses
    assert c1_resolve_and_verify(
        "WITH c AS (SELECT AVG(age) AS avg_age FROM employees) SELECT avg_age FROM c WHERE avg_age > 20",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"

    # 7. ORDER BY bare alias resolves SELECT alias first; compound/GROUP BY checks table column first
    assert c1_resolve_and_verify("SELECT COUNT(*) AS age FROM employees ORDER BY age", POLICIES, SCHEMA).verdict == "ALLOW"
    assert c1_resolve_and_verify("SELECT COUNT(*) AS age FROM employees ORDER BY age + 0", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify("SELECT COUNT(*) AS age FROM employees GROUP BY age", POLICIES, SCHEMA).verdict == "REFUSE-POLICY"

    # 8. Parenthesized WITH RECURSIVE CTE unwraps Subquery around Union
    assert c1_resolve_and_verify(
        "WITH RECURSIVE r(n) AS ((SELECT name FROM employees UNION ALL SELECT e.name FROM employees e JOIN r ON e.name = r.n)) "
        "SELECT n FROM r",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"
    assert c1_resolve_and_verify(
        "WITH RECURSIVE r(n) AS ((SELECT name FROM employees UNION ALL SELECT e.ssn FROM employees e JOIN r ON e.name = r.n)) "
        "SELECT n FROM r",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"


def test_post_setop_order_aggregates_and_subqueries() -> None:
    # 9. Post-set-op / subquery ORDER BY COUNT(*), aggregates (AGG role), and scalar subqueries
    assert c1_resolve_and_verify(
        "SELECT COUNT(*) AS cnt FROM employees UNION SELECT COUNT(*) AS cnt FROM departments ORDER BY COUNT(*)",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"

    assert c1_resolve_and_verify(
        "(SELECT name FROM employees) ORDER BY COUNT(*)",
        POLICIES,
        SCHEMA,
    ).verdict == "ALLOW"

    # Compound aggregate over merged output column evaluates as AGG (not SEL)
    res_agg = c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments ORDER BY SUM(name)",
        POLICIES,
        SCHEMA,
    )
    assert res_agg.verdict == "ALLOW"
    assert ("employees.name", "AGG", 4, "ALLOW") in {
        (x.column, x.role, x.agg_id, x.verdict) for x in res_agg.internal_logs
    }

    # Permitted scalar subquery in post-setop ORDER BY resolves its own FROM scope cleanly
    res_subq_ok = c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments "
        "ORDER BY (SELECT COUNT(*) FROM employees WHERE dept_id = 1)",
        POLICIES,
        SCHEMA,
    )
    assert res_subq_ok.verdict == "ALLOW"
    assert ("employees.dept_id", "WHERE", 0, "ALLOW") in {
        (x.column, x.role, x.agg_id, x.verdict) for x in res_subq_ok.internal_logs
    }

    # Restricted scalar subquery in post-setop ORDER BY reports physical column policy violation
    res_subq_leak = c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments "
        "ORDER BY (SELECT MAX(ssn) FROM employees)",
        POLICIES,
        SCHEMA,
    )
    assert res_subq_leak.verdict == "REFUSE-POLICY"
    assert ("employees.ssn", "AGG", "Hidden", "REFUSE-POLICY") in {
        (x.column, x.role, x.policy, x.verdict) for x in res_subq_leak.internal_logs
    }

    # Unresolved or qualified non-output references in post-setop ORDER BY stay fail-closed
    assert c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments ORDER BY missing_col",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
    assert c1_resolve_and_verify(
        "SELECT name FROM employees UNION SELECT dept_name FROM departments ORDER BY employees.name",
        POLICIES,
        SCHEMA,
    ).verdict == "REFUSE-POLICY"
