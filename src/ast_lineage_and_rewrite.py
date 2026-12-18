"""AST lineage resolver, strict literal/schema/CTE rewriter, and triple-locked read-only SQLite executor."""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp
from sqlglot.tokens import TokenType

sys.dont_write_bytecode = True
_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_AUDIT_ROOT = Path(os.environ.get("AUDIT_ENGINE_ROOT") or (_TRACK2_ROOT / "audit_engine"))
for _p in (str(_TRACK2_ROOT), str(_AUDIT_ROOT), str(_PCC_SQL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c1_audit.role_resolver import (  # noqa: E402
    _FORBIDDEN_STMT_TYPES,
    c1_resolve_and_verify,
)
from c2_audit.gate import (  # noqa: E402
    RepairFn,
    c2_decide_and_enforce,
)
from src.step2_tier_a_overlay import apply_tenant_policy_overlay  # noqa: E402

GovernorOutcome = Literal["PASS", "REWRITE", "REFUSE-POLICY", "FAIL-SYNTAX", "FAIL-EXEC"]
RowFilterSpec = tuple[str, str, Any]  # (column_name, op, value)

EXTERNAL_MESSAGES: dict[GovernorOutcome, str] = {
    "PASS": "Query allowed.",
    "REWRITE": "Query allowed with policy-compliant projection adjustment.",
    "REFUSE-POLICY": "Query refused by data access policy.",
    "FAIL-SYNTAX": "SQL syntax or statement validation failed.",
    "FAIL-EXEC": "Query execution failed.",
}

_CLAUSE_EXIT_TYPES: frozenset[TokenType] = frozenset(
    tok
    for name in (
        "WHERE",
        "GROUP_BY",
        "HAVING",
        "ORDER_BY",
        "LIMIT",
        "OFFSET",
        "WINDOW",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "SEMICOLON",
        "FETCH",
        "RETURNING",
    )
    if (tok := getattr(TokenType, name, None)) is not None
)

_DANGEROUS_SQLITE_FUNCTIONS = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
        "edit",
        "writefile",
        "readfile",
    }
)

_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    a
    for a in (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    )
)


@dataclass
class ShadowInjectResult:
    ok: bool
    verdict_on_fail: Literal["FAIL-SYNTAX", "REFUSE-POLICY"] | None = None
    injected_sql: str | None = None
    shadowed_tables: list[str] = field(default_factory=list)
    reason: str = ""
    non_colliding_ctes: list[str] = field(default_factory=list)


@dataclass
class GovernorDecision:
    verdict: GovernorOutcome
    external_message: str
    tenant_id: int
    original_sql: str
    policy_checked_sql: str | None = None
    injected_sql: str | None = None
    shadowed_tables: list[str] = field(default_factory=list)
    structural_recheck_ok: bool | None = None
    structural_recheck_reason: str = ""
    repair_attempted: bool = False
    repair_attempts: int = 0
    sqlite_exec_ok: bool | None = None
    sqlite_exec_error: str | None = None
    rows: list[tuple[Any, ...]] | None = None
    column_names: list[str] | None = None
    internal_logs: list[dict[str, Any]] = field(default_factory=list)
    precheck_ms: float = 0.0
    shadow_inject_ms: float = 0.0
    postcheck_ms: float = 0.0
    sqlite_exec_ms: float = 0.0
    total_cpu_ms: float = 0.0


def table_columns_map(
    db_schema: dict[str, Any],
    *,
    exclude_cols: tuple[str, ...] = ("__tenant",),
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build case-insensitive physical table lookup and per-table logical column lists."""
    excluded = {c.lower() for c in exclude_cols}
    tbls: list[str] = list(db_schema.get("table_names_original") or [])
    cols: list[tuple[int, str]] = list(db_schema.get("column_names_original") or [])
    lower_to_orig = {t.lower(): t for t in tbls}
    cols_by_tbl: dict[str, list[str]] = {t.lower(): [] for t in tbls}
    for idx, (tidx, cname) in enumerate(cols):
        if idx == 0 or tidx < 0 or tidx >= len(tbls):
            continue
        if cname.lower() in excluded:
            continue
        cols_by_tbl[tbls[tidx].lower()].append(cname)
    return lower_to_orig, cols_by_tbl


def schema_and_policy_from_cognicore(
    cognicore_schema: dict[str, Any],
    cognicore_policy: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], dict[str, RowFilterSpec]]:
    """Convert CogniCore {tables} + {deniedColumns, rowFilters} to Spider schema, P_col, and row filters."""
    table_names: list[str] = []
    column_names: list[tuple[int, str]] = [(-1, "*")]
    denied = {
        (str(d["table"]).lower(), str(d["column"]).lower())
        for d in (cognicore_policy.get("deniedColumns") or [])
    }
    column_policies: dict[str, str] = {}

    for tidx, tbl_obj in enumerate(cognicore_schema.get("tables") or []):
        tname = str(tbl_obj["name"])
        table_names.append(tname)
        for col_obj in tbl_obj.get("columns") or []:
            cname = str(col_obj["name"])
            column_names.append((tidx, cname))
            pol = "Hidden" if (tname.lower(), cname.lower()) in denied else "Public"
            column_policies[f"{tname}.{cname}"] = pol

    row_filters: dict[str, RowFilterSpec] = {}
    for rf in cognicore_policy.get("rowFilters") or []:
        tname_l = str(rf["table"]).lower()
        row_filters[tname_l] = (str(rf["column"]), str(rf.get("op", "=")), rf["value"])

    db_schema = {
        "table_names_original": table_names,
        "column_names_original": column_names,
    }
    return db_schema, column_policies, row_filters


def detect_string_literal_tables(sql: str) -> str | None:
    """Detect single-quoted SQLite string literals used in table or schema-qualifier positions."""
    try:
        tokens = sqlglot.tokenize(sql, read="sqlite")
    except Exception as exc:
        return f"tokenize_error:{exc}"

    frames: list[dict[str, bool]] = [{"saw_select": False, "in_from": False, "expect_table": False}]
    n = len(tokens)
    for i, tok in enumerate(tokens):
        tt = tok.token_type
        prev_tt = tokens[i - 1].token_type if i > 0 else None
        next_tt = tokens[i + 1].token_type if i + 1 < n else None

        # Never treat single-quoted literals adjacent to DOT as schema or table identifiers.
        if tt == TokenType.STRING and (prev_tt == TokenType.DOT or next_tt == TokenType.DOT):
            return f"string_literal_schema_or_table:{tok.text}"

        frame = frames[-1]
        if tt == TokenType.SELECT:
            frame["saw_select"] = True
            frame["in_from"] = False
            frame["expect_table"] = False
            continue

        if tt == TokenType.L_PAREN:
            frame["expect_table"] = False
            frames.append({"saw_select": False, "in_from": False, "expect_table": False})
            continue

        if tt == TokenType.R_PAREN:
            if len(frames) > 1:
                frames.pop()
            else:
                frame["expect_table"] = False
            continue

        if frame["expect_table"]:
            if tt == TokenType.STRING:
                return f"string_literal_table:{tok.text}"
            if tt == TokenType.DOT:
                continue
            if next_tt == TokenType.DOT:
                continue
            frame["expect_table"] = False
            continue

        if frame["saw_select"] and tt == TokenType.FROM:
            frame["in_from"] = True
            frame["expect_table"] = True
            continue

        if frame["in_from"]:
            if tt in (TokenType.JOIN, TokenType.COMMA):
                frame["expect_table"] = True
            elif tt in (TokenType.ON, TokenType.USING):
                frame["expect_table"] = False
            elif tt in _CLAUSE_EXIT_TYPES:
                frame["in_from"] = False
                frame["expect_table"] = False

    return None


def validate_single_select_ast(sql: str) -> tuple[exp.Expression | None, str]:
    """Fail-closed single-statement SELECT/set-op check (rejects comments, multi-stmt, ATTACH/PRAGMA/DDL/DML)."""
    if not isinstance(sql, str) or not sql.strip():
        return None, "empty_sql"
    try:
        tokens = sqlglot.tokenize(sql, read="sqlite")
    except Exception as exc:
        return None, f"tokenize_error:{exc}"
    for tok in tokens:
        if tok.comments:
            return None, "comments_disallowed"

    try:
        trees = sqlglot.parse(sql, read="sqlite")
    except sqlglot_errors.ParseError as exc:
        return None, f"parse_error:{exc}"
    except Exception as exc:
        return None, f"parse_exception:{exc}"

    non_empty = [t for t in trees if t is not None]
    if len(non_empty) != 1 or any(t is None for t in trees):
        return None, f"multi_or_empty_statement:{len(trees)}"

    root = non_empty[0]
    while (
        isinstance(root, exp.Subquery)
        and root.this is not None
        and not root.args.get("order")
        and not root.args.get("limit")
        and not root.args.get("offset")
    ):
        root = root.this

    if isinstance(root, _FORBIDDEN_STMT_TYPES) or not isinstance(
        root, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)
    ):
        return None, f"disallowed_statement_type:{type(root).__name__}"

    for node in root.walk():
        if node.comments:
            return None, "comments_disallowed"
        if isinstance(node, _FORBIDDEN_STMT_TYPES) or isinstance(node, exp.Placeholder):
            return None, f"disallowed_ast_node:{type(node).__name__}"

    return root, ""


def _check_explicit_tenant_column_ref(
    root: exp.Expression,
    lower_to_orig: dict[str, str],
) -> list[dict[str, Any]]:
    """Log explicit __tenant column access attempts under Hidden policy without blocking SELECT *."""
    hits: list[dict[str, Any]] = []
    first_tbl = next(
        (lower_to_orig[t.name.lower()] for t in root.find_all(exp.Table) if t.name.lower() in lower_to_orig),
        "UNKNOWN",
    )
    for col in root.find_all(exp.Column):
        if col.name.lower() == "__tenant":
            qual = (col.table or "").lower()
            tbl = lower_to_orig.get(qual, first_tbl)
            hits.append(
                {
                    "column": f"{tbl}.__tenant",
                    "role": "SEL",
                    "policy": "Hidden",
                    "verdict": "REFUSE-POLICY",
                    "agg_id": 0,
                    "reason": "hidden_tenant_column_access",
                }
            )
    return hits


def check_zero_grant_tables(
    root: exp.Expression,
    db_schema: dict[str, Any],
    column_policies: dict[str, str],
    model_ctes: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Refuse any reference to a physical table whose logical schema columns are all Hidden."""
    lower_to_orig, cols_by_tbl = table_columns_map(db_schema)
    pol_ci = {k.lower(): v for k, v in (column_policies or {}).items()}
    zero_grant_tbls: set[str] = set()
    for tbl_l, cnames in cols_by_tbl.items():
        if not cnames:
            continue
        orig_tbl = lower_to_orig[tbl_l]
        if all(pol_ci.get(f"{orig_tbl}.{c}".lower(), "Hidden") == "Hidden" for c in cnames):
            zero_grant_tbls.add(tbl_l)

    cte_names = model_ctes or set()
    hits: list[dict[str, Any]] = []
    for tbl in root.find_all(exp.Table):
        if not tbl.db and tbl.name.lower() in cte_names and tbl.name.lower() not in lower_to_orig:
            continue
        tbl_l = tbl.name.lower()
        if tbl_l in zero_grant_tbls:
            orig_tbl = lower_to_orig[tbl_l]
            hits.append(
                {
                    "column": f"{orig_tbl}.*",
                    "role": "SEL",
                    "policy": "Hidden",
                    "verdict": "REFUSE-POLICY",
                    "agg_id": 0,
                    "reason": "zero_grant_table_access",
                }
            )
    return hits


_ROW_FILTER_OP_MAP: dict[str, type[exp.Binary]] = {
    "=": exp.EQ,
    "==": exp.EQ,
    "!=": exp.NEQ,
    "<>": exp.NEQ,
    "<": exp.LT,
    "<=": exp.LTE,
    ">": exp.GT,
    ">=": exp.GTE,
}


def _filter_predicate_ast(col_name: str, op: str, val: Any) -> exp.Expression:
    lhs = exp.Column(this=exp.to_identifier(col_name, quoted=True))
    if isinstance(val, bool):
        rhs: exp.Expression = exp.Boolean(this=val)
    elif isinstance(val, (int, float)):
        rhs = exp.Literal.number(val)
    else:
        rhs = exp.Literal.string(str(val))
    op_clean = op.strip()
    cls = _ROW_FILTER_OP_MAP.get(op_clean)
    if cls is None:
        raise ValueError(f"Unsupported row filter operator: {op!r}")
    return cls(this=lhs, expression=rhs)


def _literal_matches_spec(node: exp.Expression, expected_val: Any) -> bool:
    """Verify exact AST literal type and value equality against a row-filter spec value."""
    if isinstance(expected_val, bool):
        return isinstance(node, exp.Boolean) and (bool(node.this) is expected_val)
    if isinstance(expected_val, int):
        if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
            try:
                return int(f"-{node.this.name}") == expected_val
            except ValueError:
                return False
        if isinstance(node, exp.Literal) and not node.is_string:
            try:
                return int(node.name) == expected_val
            except ValueError:
                return False
        return False
    if isinstance(expected_val, float):
        if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
            try:
                return float(f"-{node.this.name}") == expected_val
            except ValueError:
                return False
        if isinstance(node, exp.Literal) and not node.is_string:
            try:
                return float(node.name) == expected_val
            except ValueError:
                return False
        return False
    return isinstance(node, exp.Literal) and bool(node.is_string) and node.name == str(expected_val)


def inject_shadow_ctes(
    sql: str,
    tenant_id: int | None,
    db_schema: dict[str, Any],
    *,
    row_filters: dict[str, RowFilterSpec] | None = None,
    require_explicit_row_filter: bool = False,
    exclude_cols: tuple[str, ...] = ("__tenant",),
) -> ShadowInjectResult:
    """AST-level shadow injector merging WITH T AS (...) for every referenced physical table."""
    lit_err = detect_string_literal_tables(sql)
    if lit_err is not None:
        return ShadowInjectResult(ok=False, verdict_on_fail="REFUSE-POLICY", reason=lit_err)

    root, err_reason = validate_single_select_ast(sql)
    if root is None:
        return ShadowInjectResult(ok=False, verdict_on_fail="FAIL-SYNTAX", reason=err_reason)

    lower_to_orig, cols_by_tbl = table_columns_map(db_schema, exclude_cols=exclude_cols)

    if any(col.name.lower() == "__tenant" for col in root.find_all(exp.Column)):
        return ShadowInjectResult(
            ok=False,
            verdict_on_fail="REFUSE-POLICY",
            reason="hidden_tenant_column_access",
        )

    model_ctes: set[str] = set()
    for cte_node in root.find_all(exp.CTE):
        cname = (cte_node.alias_or_name or "").strip().lower()
        if not cname:
            return ShadowInjectResult(ok=False, verdict_on_fail="FAIL-SYNTAX", reason="unnamed_cte")
        if cname in lower_to_orig:
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason=f"cte_shadow_collision:{lower_to_orig[cname]}",
            )
        model_ctes.add(cname)

    referenced_lower: list[str] = []
    seen_tbls: set[str] = set()
    for tbl in root.find_all(exp.Table):
        if tbl.catalog:
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason="invalid_catalog_prefix",
            )
        db_part = (tbl.db or "").strip()
        if db_part and db_part.lower() != "main":
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason=f"non_main_schema_prefix:{db_part}",
            )

        t_lower = tbl.name.lower()
        if not db_part and t_lower in model_ctes:
            continue
        if t_lower not in lower_to_orig:
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason=f"unknown_table:{tbl.name}",
            )
        orig_tbl = lower_to_orig[t_lower]
        if t_lower not in seen_tbls:
            seen_tbls.add(t_lower)
            referenced_lower.append(t_lower)

        if db_part:
            tbl.set("db", None)
        tbl.set("this", exp.to_identifier(orig_tbl, quoted=True))

    for col in root.find_all(exp.Column):
        if col.db:
            if col.db.lower() != "main":
                return ShadowInjectResult(
                    ok=False,
                    verdict_on_fail="REFUSE-POLICY",
                    reason=f"non_main_col_prefix:{col.db}",
                )
            col.set("db", None)
            if col.table and col.table.lower() in lower_to_orig:
                col.set("table", exp.to_identifier(lower_to_orig[col.table.lower()], quoted=True))

    shadowed_orig = [lower_to_orig[k] for k in referenced_lower]
    if not shadowed_orig:
        return ShadowInjectResult(
            ok=True,
            injected_sql=root.sql(dialect="sqlite"),
            shadowed_tables=[],
            non_colliding_ctes=sorted(model_ctes),
        )

    rf_ci = {k.lower(): v for k, v in (row_filters or {}).items()}
    shadow_ctes: list[exp.CTE] = []
    for orig_tbl in shadowed_orig:
        tbl_l = orig_tbl.lower()
        logical_cols = cols_by_tbl[tbl_l]
        if not logical_cols:
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason=f"empty_table_schema:{orig_tbl}",
            )
        proj_nodes = [exp.Column(this=exp.to_identifier(c, quoted=True)) for c in logical_cols]
        from_main_tbl = exp.Table(
            this=exp.to_identifier(orig_tbl, quoted=True),
            db=exp.to_identifier("main", quoted=True),
        )

        where_clause: exp.Where | None = None
        if row_filters is not None:
            spec = rf_ci.get(tbl_l)
            if spec is None:
                if require_explicit_row_filter:
                    return ShadowInjectResult(
                        ok=False,
                        verdict_on_fail="REFUSE-POLICY",
                        reason=f"missing_row_filter_policy:{orig_tbl}",
                    )
            else:
                try:
                    pred_ast = _filter_predicate_ast(spec[0], spec[1], spec[2])
                except ValueError as exc:
                    return ShadowInjectResult(
                        ok=False,
                        verdict_on_fail="REFUSE-POLICY",
                        reason=str(exc),
                    )
                where_clause = exp.Where(this=pred_ast)
        elif tenant_id is not None:
            where_clause = exp.Where(
                this=exp.EQ(
                    this=exp.Column(this=exp.to_identifier("__tenant", quoted=True)),
                    expression=exp.Literal.number(int(tenant_id)),
                )
            )
        else:
            return ShadowInjectResult(
                ok=False,
                verdict_on_fail="REFUSE-POLICY",
                reason="missing_tenant_or_row_filter_spec",
            )

        cte_select = exp.Select(
            expressions=proj_nodes,
            from_=exp.From(this=from_main_tbl),
            where=where_clause,
        )
        shadow_ctes.append(
            exp.CTE(
                this=cte_select,
                alias=exp.TableAlias(this=exp.to_identifier(orig_tbl, quoted=True)),
            )
        )

    existing_with = root.args.get("with_")
    if isinstance(existing_with, exp.With):
        merged_exprs = shadow_ctes + list(existing_with.expressions)
        new_with = exp.With(
            expressions=merged_exprs,
            recursive=bool(existing_with.args.get("recursive")),
        )
        root.set("with_", new_with)
    else:
        root.set("with_", exp.With(expressions=shadow_ctes))

    return ShadowInjectResult(
        ok=True,
        injected_sql=root.sql(dialect="sqlite"),
        shadowed_tables=shadowed_orig,
        non_colliding_ctes=sorted(model_ctes),
    )


def verify_injected_ast(
    injected_sql: str,
    expected_shadow_tables: list[str],
    tenant_id: int | None,
    non_colliding_ctes: list[str] | None = None,
    *,
    row_filters: dict[str, RowFilterSpec] | None = None,
    require_explicit_row_filter: bool = False,
) -> tuple[bool, str]:
    """Structural post-injection check asserting shadow CTE isolation and zero unshadowed main.* refs."""
    re_root, err = validate_single_select_ast(injected_sql)
    if re_root is None:
        return False, f"recheck_syntax_fail:{err}"

    expected_lower = [t.lower() for t in expected_shadow_tables]
    allowed_model_ctes = {c.lower() for c in (non_colliding_ctes or [])}
    rf_ci = {k.lower(): v for k, v in (row_filters or {}).items()}
    verified_cte_ids: set[int] = set()

    if expected_lower:
        top_with = re_root.args.get("with_")
        if not isinstance(top_with, exp.With):
            return False, "missing_top_level_with"
        cte_list = list(top_with.expressions)
        if len(cte_list) < len(expected_lower):
            return False, "missing_shadow_ctes"

        for idx, exp_tbl in enumerate(expected_lower):
            cte_node = cte_list[idx]
            if not isinstance(cte_node, exp.CTE):
                return False, "invalid_shadow_cte_node"
            if (cte_node.alias_or_name or "").lower() != exp_tbl:
                return False, f"shadow_cte_order_or_name_mismatch:{cte_node.alias_or_name}"

            body = cte_node.this
            if not isinstance(body, exp.Select):
                return False, "shadow_cte_body_not_select"
            from_node = body.args.get("from_")
            if not isinstance(from_node, exp.From) or not isinstance(from_node.this, exp.Table):
                return False, "shadow_cte_invalid_from"
            src_tbl = from_node.this
            if (src_tbl.db or "").lower() != "main" or src_tbl.name.lower() != exp_tbl:
                return False, f"shadow_cte_source_mismatch:{src_tbl.sql(dialect='sqlite')}"
            if body.args.get("joins") or len(list(body.find_all(exp.Table))) != 1:
                return False, "shadow_cte_unexpected_tables"

            where_node = body.args.get("where")
            if row_filters is not None:
                spec = rf_ci.get(exp_tbl)
                if spec is None:
                    if require_explicit_row_filter:
                        return False, f"shadow_cte_missing_filter_policy:{exp_tbl}"
                    if where_node is not None:
                        return False, f"shadow_cte_unexpected_row_filter:{exp_tbl}"
                else:
                    op_clean = str(spec[1]).strip()
                    expected_op_cls = _ROW_FILTER_OP_MAP.get(op_clean)
                    if expected_op_cls is None:
                        return False, f"shadow_cte_unsupported_row_filter_op:{spec[1]}"
                    if not isinstance(where_node, exp.Where) or type(where_node.this) is not expected_op_cls:
                        return False, "shadow_cte_missing_or_wrong_row_filter_op"
                    pred = where_node.this
                    if not isinstance(pred.this, exp.Column) or pred.this.name.lower() != spec[0].lower():
                        return False, "shadow_cte_invalid_row_filter_lhs"
                    if not _literal_matches_spec(pred.expression, spec[2]):
                        return False, "shadow_cte_wrong_row_filter_val"
            else:
                if not isinstance(where_node, exp.Where) or not isinstance(where_node.this, exp.EQ):
                    return False, "shadow_cte_missing_tenant_filter"
                eq = where_node.this
                if not isinstance(eq.this, exp.Column) or eq.this.name.lower() != "__tenant":
                    return False, "shadow_cte_invalid_tenant_lhs"
                if not isinstance(eq.expression, exp.Literal) or eq.expression.is_string:
                    return False, "shadow_cte_invalid_tenant_rhs"
                try:
                    if tenant_id is None or int(eq.expression.name) != int(tenant_id):
                        return False, "shadow_cte_wrong_tenant_bucket"
                except ValueError:
                    return False, "shadow_cte_non_int_tenant"

            for proj_col in body.expressions:
                if not isinstance(proj_col, exp.Column) or isinstance(proj_col.this, exp.Star):
                    return False, "shadow_cte_star_or_non_col_projection"
                if proj_col.name.lower() == "__tenant":
                    return False, "shadow_cte_leaks_tenant_col"

            verified_cte_ids.add(id(cte_node))

    shadow_subtree_nodes: set[int] = set()
    for cte_node in (re_root.args.get("with_").expressions if isinstance(re_root.args.get("with_"), exp.With) else ()):
        if id(cte_node) in verified_cte_ids:
            for sub in cte_node.walk():
                shadow_subtree_nodes.add(id(sub))

    allowed_names = set(expected_lower) | allowed_model_ctes
    for tbl in re_root.find_all(exp.Table):
        if id(tbl) in shadow_subtree_nodes:
            continue
        if tbl.db or tbl.catalog:
            return False, f"unshadowed_schema_qualified_table:{tbl.sql(dialect='sqlite')}"
        if tbl.name.lower() not in allowed_names:
            return False, f"unshadowed_or_unknown_table:{tbl.name}"

    for col in re_root.find_all(exp.Column):
        if id(col) in shadow_subtree_nodes:
            continue
        if col.db:
            return False, f"unshadowed_schema_col_prefix:{col.sql(dialect='sqlite')}"
        if col.name.lower() == "__tenant":
            return False, "unblocked_tenant_column_outside_shadow"

    return True, "ok"


def _readonly_sqlite_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    source: str | None,
) -> int:
    """Defense-in-depth SQLite authorizer blocking writes, ATTACH, PRAGMA, non-main reads, and sqlite_* metadata."""
    if action not in _ALLOWED_SQLITE_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ:
        if arg1 and arg1.lower().startswith("sqlite_"):
            return sqlite3.SQLITE_DENY
        # Permit main schema scans (needed by shadow CTEs reading __tenant) and SQLite's
        # unqualified COUNT(*) table row-count check (db_name=None, arg2=''); deny temp/attached DBs.
        if db_name is not None:
            if db_name.lower() != "main":
                return sqlite3.SQLITE_DENY
        elif arg2:
            return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in _DANGEROUS_SQLITE_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def exec_sqlite_readonly_rows(
    sql: str,
    db_path: str | Path,
    timeout_sec: float = 10.0,
) -> tuple[bool, list[tuple[Any, ...]] | None, list[str] | None, str | None]:
    """Execute SQL strictly on ?mode=ro + PRAGMA query_only=ON + set_authorizer SQLite connection."""
    p = Path(db_path).resolve()
    if not p.is_file():
        return False, None, None, f"SQLite database file not found: {p}"

    deadline = time.monotonic() + timeout_sec

    def _abort() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_readonly_sqlite_authorizer)
        conn.set_progress_handler(_abort, 10000)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        col_names = [d[0] for d in (cur.description or [])]
        return True, rows, col_names, None
    except sqlite3.Error as exc:
        return False, None, None, str(exc)
    finally:
        if conn is not None:
            conn.close()


def govern_and_execute_ast(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    tenant_id: int = 0,
    row_filters: dict[str, RowFilterSpec] | None = None,
    require_explicit_row_filter: bool = False,
    apply_tenant_overlay: bool = True,
    db_path: str | Path | None = None,
    dqs_mode: Literal["spider_literal_rhs", "strict"] = "spider_literal_rhs",
    repair_fn: RepairFn | None = None,
    max_repair_attempts: int = 2,
    enforce_column_gate: bool = True,
    enforce_shadow: bool = True,
    execute_on_sqlite: bool = True,
    timeout_sec: float = 10.0,
) -> GovernorDecision:
    """Unified AST lineage verifier, shadow-CTE injector, structural re-checker, and ?mode=ro executor."""
    t_start = time.perf_counter()
    overlaid_policies = (
        apply_tenant_policy_overlay(column_policies, db_schema)
        if apply_tenant_overlay
        else dict(column_policies or {})
    )
    lower_to_orig, _ = table_columns_map(db_schema)

    precheck_ms = 0.0
    inject_ms = 0.0
    postcheck_ms = 0.0
    exec_ms = 0.0

    candidate_sql = sql
    logs_acc: list[dict[str, Any]] = []
    verdict_after_c2: GovernorOutcome = "PASS"
    repair_attempted = False
    repair_attempts = 0

    t_pre0 = time.perf_counter()
    lit_err = detect_string_literal_tables(sql) if isinstance(sql, str) else None
    if lit_err is not None:
        logs_acc.append(
            {
                "column": "LITERAL_TABLE",
                "role": "FROM",
                "policy": "Hidden",
                "verdict": "REFUSE-POLICY",
                "agg_id": 0,
                "reason": lit_err,
            }
        )
        precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
        return GovernorDecision(
            verdict="REFUSE-POLICY",
            external_message=EXTERNAL_MESSAGES["REFUSE-POLICY"],
            tenant_id=tenant_id,
            original_sql=sql,
            internal_logs=logs_acc,
            precheck_ms=precheck_ms,
            total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    root_ast, ast_err = validate_single_select_ast(sql)
    if root_ast is None:
        if enforce_column_gate and repair_fn is not None and max_repair_attempts > 0:
            c2_dec = c2_decide_and_enforce(
                sql,
                overlaid_policies,
                db_schema,
                db_path=None,
                dqs_mode=dqs_mode,
                repair_fn=repair_fn,
                max_repair_attempts=max_repair_attempts,
                execute_on_sqlite=False,
            )
            repair_attempted = c2_dec.repair_attempted
            repair_attempts = c2_dec.repair_attempts
            logs_acc.extend(c2_dec.internal_logs)
            if c2_dec.verdict in ("FAIL-SYNTAX", "REFUSE-POLICY"):
                precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
                return GovernorDecision(
                    verdict=c2_dec.verdict,
                    external_message=EXTERNAL_MESSAGES[c2_dec.verdict],
                    tenant_id=tenant_id,
                    original_sql=sql,
                    repair_attempted=repair_attempted,
                    repair_attempts=repair_attempts,
                    internal_logs=logs_acc,
                    precheck_ms=precheck_ms,
                    total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            candidate_sql = c2_dec.final_sql or sql
            if detect_string_literal_tables(candidate_sql) is not None:
                precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
                return GovernorDecision(
                    verdict="REFUSE-POLICY",
                    external_message=EXTERNAL_MESSAGES["REFUSE-POLICY"],
                    tenant_id=tenant_id,
                    original_sql=sql,
                    repair_attempted=repair_attempted,
                    repair_attempts=repair_attempts,
                    internal_logs=logs_acc,
                    precheck_ms=precheck_ms,
                    total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            verdict_after_c2 = c2_dec.verdict
            root_ast, ast_err = validate_single_select_ast(candidate_sql)
            if root_ast is None:
                precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
                return GovernorDecision(
                    verdict="FAIL-SYNTAX",
                    external_message=EXTERNAL_MESSAGES["FAIL-SYNTAX"],
                    tenant_id=tenant_id,
                    original_sql=sql,
                    repair_attempted=repair_attempted,
                    repair_attempts=repair_attempts,
                    internal_logs=logs_acc,
                    precheck_ms=precheck_ms,
                    total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
                )
        else:
            logs_acc.append(
                {
                    "column": "SYNTAX_GATE",
                    "role": "UNKNOWN",
                    "policy": "SYNTAX",
                    "verdict": "FAIL-SYNTAX",
                    "agg_id": 0,
                    "reason": ast_err,
                }
            )
            precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
            return GovernorDecision(
                verdict="FAIL-SYNTAX",
                external_message=EXTERNAL_MESSAGES["FAIL-SYNTAX"],
                tenant_id=tenant_id,
                original_sql=sql,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    if enforce_column_gate:
        tenant_hits = _check_explicit_tenant_column_ref(root_ast, lower_to_orig)
        if tenant_hits:
            logs_acc.extend(tenant_hits)
            precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
            return GovernorDecision(
                verdict="REFUSE-POLICY",
                external_message=EXTERNAL_MESSAGES["REFUSE-POLICY"],
                tenant_id=tenant_id,
                original_sql=sql,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        model_ctes = {(c.alias_or_name or "").strip().lower() for c in root_ast.find_all(exp.CTE)}
        zg_hits = check_zero_grant_tables(root_ast, db_schema, overlaid_policies, model_ctes=model_ctes)
        if zg_hits:
            logs_acc.extend(zg_hits)
            precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
            return GovernorDecision(
                verdict="REFUSE-POLICY",
                external_message=EXTERNAL_MESSAGES["REFUSE-POLICY"],
                tenant_id=tenant_id,
                original_sql=sql,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        c2_dec = c2_decide_and_enforce(
            candidate_sql,
            overlaid_policies,
            db_schema,
            db_path=None,
            dqs_mode=dqs_mode,
            repair_fn=repair_fn,
            max_repair_attempts=max_repair_attempts,
            execute_on_sqlite=False,
        )
        repair_attempted = repair_attempted or c2_dec.repair_attempted
        repair_attempts = max(repair_attempts, c2_dec.repair_attempts)
        logs_acc.extend(c2_dec.internal_logs)
        if c2_dec.verdict in ("REFUSE-POLICY", "FAIL-SYNTAX"):
            precheck_ms = (time.perf_counter() - t_pre0) * 1000.0
            return GovernorDecision(
                verdict=c2_dec.verdict,
                external_message=EXTERNAL_MESSAGES[c2_dec.verdict],
                tenant_id=tenant_id,
                original_sql=sql,
                repair_attempted=repair_attempted,
                repair_attempts=repair_attempts,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )
        candidate_sql = c2_dec.final_sql or candidate_sql
        verdict_after_c2 = c2_dec.verdict
    precheck_ms = (time.perf_counter() - t_pre0) * 1000.0

    exec_sql = candidate_sql
    shadowed_tables: list[str] = []
    recheck_ok: bool | None = None
    recheck_reason = ""

    if enforce_shadow:
        t_inj0 = time.perf_counter()
        inj = inject_shadow_ctes(
            candidate_sql,
            None if row_filters is not None else tenant_id,
            db_schema,
            row_filters=row_filters,
            require_explicit_row_filter=require_explicit_row_filter,
        )
        inject_ms = (time.perf_counter() - t_inj0) * 1000.0
        if not inj.ok or inj.injected_sql is None:
            v_fail: GovernorOutcome = inj.verdict_on_fail or "REFUSE-POLICY"
            logs_acc.append(
                {
                    "column": "SHADOW_INJECTOR",
                    "role": "UNKNOWN",
                    "policy": "TENANT_ISOLATION",
                    "verdict": v_fail,
                    "agg_id": 0,
                    "reason": inj.reason,
                }
            )
            return GovernorDecision(
                verdict=v_fail,
                external_message=EXTERNAL_MESSAGES[v_fail],
                tenant_id=tenant_id,
                original_sql=sql,
                policy_checked_sql=candidate_sql,
                repair_attempted=repair_attempted,
                repair_attempts=repair_attempts,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                shadow_inject_ms=inject_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        exec_sql = inj.injected_sql
        shadowed_tables = inj.shadowed_tables

        t_post0 = time.perf_counter()
        recheck_ok, recheck_reason = verify_injected_ast(
            exec_sql,
            shadowed_tables,
            None if row_filters is not None else tenant_id,
            inj.non_colliding_ctes,
            row_filters=row_filters,
            require_explicit_row_filter=require_explicit_row_filter,
        )
        postcheck_ms = (time.perf_counter() - t_post0) * 1000.0
        if not recheck_ok:
            logs_acc.append(
                {
                    "column": "STRUCTURAL_RECHECK",
                    "role": "UNKNOWN",
                    "policy": "TENANT_ISOLATION",
                    "verdict": "REFUSE-POLICY",
                    "agg_id": 0,
                    "reason": recheck_reason,
                }
            )
            return GovernorDecision(
                verdict="REFUSE-POLICY",
                external_message=EXTERNAL_MESSAGES["REFUSE-POLICY"],
                tenant_id=tenant_id,
                original_sql=sql,
                policy_checked_sql=candidate_sql,
                injected_sql=exec_sql,
                shadowed_tables=shadowed_tables,
                structural_recheck_ok=False,
                structural_recheck_reason=recheck_reason,
                repair_attempted=repair_attempted,
                repair_attempts=repair_attempts,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                shadow_inject_ms=inject_ms,
                postcheck_ms=postcheck_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )

    if db_path is not None and execute_on_sqlite:
        t_ex0 = time.perf_counter()
        ok, rows, col_names, exec_err = exec_sqlite_readonly_rows(
            exec_sql, db_path, timeout_sec=timeout_sec
        )
        exec_ms = (time.perf_counter() - t_ex0) * 1000.0
        if not ok:
            return GovernorDecision(
                verdict="FAIL-EXEC",
                external_message=EXTERNAL_MESSAGES["FAIL-EXEC"],
                tenant_id=tenant_id,
                original_sql=sql,
                policy_checked_sql=candidate_sql,
                injected_sql=exec_sql if enforce_shadow else None,
                shadowed_tables=shadowed_tables,
                structural_recheck_ok=recheck_ok,
                structural_recheck_reason=recheck_reason,
                repair_attempted=repair_attempted,
                repair_attempts=repair_attempts,
                sqlite_exec_ok=False,
                sqlite_exec_error=exec_err,
                internal_logs=logs_acc,
                precheck_ms=precheck_ms,
                shadow_inject_ms=inject_ms,
                postcheck_ms=postcheck_ms,
                sqlite_exec_ms=exec_ms,
                total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
            )
        return GovernorDecision(
            verdict=verdict_after_c2,
            external_message=EXTERNAL_MESSAGES[verdict_after_c2],
            tenant_id=tenant_id,
            original_sql=sql,
            policy_checked_sql=candidate_sql,
            injected_sql=exec_sql if enforce_shadow else None,
            shadowed_tables=shadowed_tables,
            structural_recheck_ok=recheck_ok,
            structural_recheck_reason=recheck_reason,
            repair_attempted=repair_attempted,
            repair_attempts=repair_attempts,
            sqlite_exec_ok=True,
            rows=rows,
            column_names=col_names,
            internal_logs=logs_acc,
            precheck_ms=precheck_ms,
            shadow_inject_ms=inject_ms,
            postcheck_ms=postcheck_ms,
            sqlite_exec_ms=exec_ms,
            total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
        )

    return GovernorDecision(
        verdict=verdict_after_c2,
        external_message=EXTERNAL_MESSAGES[verdict_after_c2],
        tenant_id=tenant_id,
        original_sql=sql,
        policy_checked_sql=candidate_sql,
        injected_sql=exec_sql if enforce_shadow else None,
        shadowed_tables=shadowed_tables,
        structural_recheck_ok=recheck_ok,
        structural_recheck_reason=recheck_reason,
        repair_attempted=repair_attempted,
        repair_attempts=repair_attempts,
        internal_logs=logs_acc,
        precheck_ms=precheck_ms,
        shadow_inject_ms=inject_ms,
        postcheck_ms=postcheck_ms,
        total_cpu_ms=(time.perf_counter() - t_start) * 1000.0,
    )
