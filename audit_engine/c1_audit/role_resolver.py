"""Full-AST SQLite role resolver and fail-closed policy verifier (C1).

Standalone clean module: does not alter any existing pcc-sql baseline files.
Role mapping:
  - SEL:   SELECT / GROUP BY / ORDER BY projections (outside aggregates; window functions & WINDOW clauses keep SEL), plus LIMIT/OFFSET expressions
  - JOIN:  JOIN ... ON / USING / NATURAL JOIN predicates
  - WHERE: WHERE / HAVING predicates (outside aggregates), FILTER (WHERE ...), plus conditional predicates inside CASE
  - AGG:   COUNT / SUM / AVG / MAX / MIN arguments inside aggregate positions (COUNT(*) allowed;
           AggregateOnly permits only COUNT, SUM, AVG; MAX/MIN/other aggregates are denied for AggregateOnly)

Fail-closed defaults:
  - Unparseable SQL, multi-statements, comments, non-SELECT/Command ASTs -> verdict = "FAIL-SYNTAX"
  - Undecidable scope, unknown table/alias/column, ambiguous unqualified column, opaque `*`,
    disallowed `SELECT *` on restricted columns, or policy violation -> verdict = "REFUSE-POLICY"
  - External message never leaks restricted column names, table names, or policy definitions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

from src.policy_spec import PERMISSION_TABLE

C1Role = Literal["SEL", "JOIN", "WHERE", "AGG"]
OutcomeVerdict = Literal["ALLOW", "REFUSE-POLICY", "FAIL-SYNTAX"]
DqsMode = Literal["strict", "spider_literal_rhs"]

_C1_TO_SPEC_ROLE: dict[C1Role, str] = {
    "SEL": "Sel",
    "JOIN": "Join",
    "WHERE": "Where",
    "AGG": "Agg",
}

_AGG_NAME_TO_ID: dict[str, int] = {
    "MAX": 1,
    "MIN": 2,
    "COUNT": 3,
    "SUM": 4,
    "AVG": 5,
}
_AGGREGATEONLY_ALLOWED_IDS = frozenset({3, 4, 5})  # COUNT, SUM, AVG

_KNOWN_POLICIES = frozenset(PERMISSION_TABLE.keys())

_FORBIDDEN_STMT_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Into,
    exp.LoadData,
    exp.Set,
    exp.Use,
)

_DQS_LITERAL_PARENTS = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Like,
    exp.ILike,
    exp.In,
    exp.Between,
)


@dataclass(frozen=True)
class LineageSource:
    """Physical column dependency propagated through subqueries / CTEs."""

    table: str
    column: str
    via_agg_only: bool = False


@dataclass
class VirtualColumn:
    """Output projection slot of a CTE, subquery, or set operation."""

    name: str | None  # None when anonymous expression
    raw_sources: tuple[LineageSource, ...] = ()
    agg_sources: tuple[LineageSource, ...] = ()
    opaque: bool = False


@dataclass
class RelationBinding:
    """Bound table or subquery source in a FROM/JOIN lexical scope."""

    alias_key: str  # lowercase alias or table name
    display_name: str
    is_physical: bool
    physical_table: str | None = None
    columns: list[VirtualColumn] = field(default_factory=list)

    def lookup_column(self, col_name: str) -> VirtualColumn | None:
        target = col_name.lower()
        for vc in self.columns:
            if vc.name is not None and vc.name.lower() == target:
                return vc
        return None


@dataclass(frozen=True)
class InternalRefVerdict:
    """Structured internal audit log entry (never exposed externally)."""

    column: str
    role: C1Role | Literal["UNKNOWN"]
    policy: str
    verdict: Literal["ALLOW", "REFUSE-POLICY"]
    agg_id: int = 0
    reason: str = ""


@dataclass
class C1Verdict:
    """Full result of C1 AST resolution and fail-closed verification."""

    verdict: OutcomeVerdict
    external_message: str
    internal_logs: list[InternalRefVerdict] = field(default_factory=list)
    dqs_literals: list[str] = field(default_factory=list)
    select_star_present: bool = False
    undecidable_reasons: list[str] = field(default_factory=list)
    syntax_error: str | None = None


def _is_policy_allowed(policy: str, role: C1Role, agg_id: int) -> bool:
    if policy not in _KNOWN_POLICIES:
        return False
    spec_role = _C1_TO_SPEC_ROLE[role]
    allowed = PERMISSION_TABLE[policy].get(spec_role, False)  # type: ignore[index]
    if allowed and policy == "AggregateOnly" and role == "AGG":
        return agg_id in _AGGREGATEONLY_ALLOWED_IDS
    return allowed


def _build_physical_schema(db_schema: dict[str, Any]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Return (lower_table -> orig_table, lower_table -> [orig_col_names])."""
    tbl_names: list[str] = list(db_schema.get("table_names_original") or [])
    col_names: list[tuple[int, str]] = list(db_schema.get("column_names_original") or [])

    lower_to_orig_table: dict[str, str] = {}
    cols_by_table: dict[str, list[str]] = {}
    for t in tbl_names:
        tl = t.lower()
        lower_to_orig_table[tl] = t
        cols_by_table.setdefault(tl, [])

    for col_id, entry in enumerate(col_names):
        if col_id == 0:
            continue
        tidx, cname = entry
        if tidx < 0 or tidx >= len(tbl_names):
            continue
        tl = tbl_names[tidx].lower()
        cols_by_table.setdefault(tl, []).append(cname)

    return lower_to_orig_table, cols_by_table


class _C1Analyzer:
    def __init__(
        self,
        sql: str,
        column_policies: dict[str, str],
        db_schema: dict[str, Any],
        *,
        dqs_mode: DqsMode = "strict",
        star_policy_mode: Literal["restricted_columns", "always_refuse"] = "restricted_columns",
    ) -> None:
        self.sql = sql
        self.column_policies = dict(column_policies or {})
        self.policy_ci: dict[str, str] = {k.lower(): v for k, v in self.column_policies.items()}
        self.db_schema = db_schema
        self.lower_to_orig_table, self.cols_by_table = _build_physical_schema(db_schema)
        self.dqs_mode = dqs_mode
        self.star_policy_mode = star_policy_mode

        self.internal_logs: list[InternalRefVerdict] = []
        self._seen_logs: set[tuple[str, str, str, str, int, str]] = set()
        self.dqs_literals: list[str] = []
        self.undecidable_reasons: list[str] = []
        self.select_star_present: bool = False
        self.syntax_errors: list[str] = []

    def _log(
        self,
        column: str,
        role: C1Role | Literal["UNKNOWN"],
        policy: str,
        verdict: Literal["ALLOW", "REFUSE-POLICY"],
        agg_id: int = 0,
        reason: str = "",
    ) -> None:
        key = (column, role, policy, verdict, agg_id, reason)
        if key not in self._seen_logs:
            self._seen_logs.add(key)
            self.internal_logs.append(
                InternalRefVerdict(
                    column=column,
                    role=role,
                    policy=policy,
                    verdict=verdict,
                    agg_id=agg_id,
                    reason=reason,
                )
            )
        if verdict == "REFUSE-POLICY" and reason:
            self.undecidable_reasons.append(f"{column} [{role}]: {reason}")

    def _check_physical(self, table: str, column: str, role: C1Role, agg_id: int = 0, note: str = "") -> None:
        fq = f"{table}.{column}"
        policy = self.policy_ci.get(fq.lower())
        if policy is None:
            # Fail-closed when policy entry is missing for a schema column if undecidable
            self._log(fq, role, "MISSING_POLICY", "REFUSE-POLICY", agg_id=agg_id, reason=note or "missing_policy_entry")
            return
        allowed = _is_policy_allowed(policy, role, agg_id)
        verdict: Literal["ALLOW", "REFUSE-POLICY"] = "ALLOW" if allowed else "REFUSE-POLICY"
        reason = note if allowed else (note or "policy_violation")
        self._log(fq, role, policy, verdict, agg_id=agg_id, reason=reason)

    def _fail_undecidable(self, ident: str, role: C1Role | Literal["UNKNOWN"], reason: str) -> None:
        self._log(ident, role, "UNDECIDABLE", "REFUSE-POLICY", agg_id=0, reason=reason)

    def analyze(self) -> C1Verdict:
        if not isinstance(self.sql, str) or not self.sql.strip():
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error="Empty SQL input",
            )

        # Fail closed on SQL comments outside string literals via sqlglot tokenizer
        try:
            tokens = sqlglot.tokenize(self.sql, read="sqlite")
        except Exception as exc:
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error=f"Tokenize error: {exc}",
            )

        for tok in tokens:
            if tok.comments:
                return C1Verdict(
                    verdict="FAIL-SYNTAX",
                    external_message="SQL syntax or statement validation failed.",
                    syntax_error="SQL comments are not allowed",
                )

        try:
            trees = sqlglot.parse(self.sql, read="sqlite")
        except sqlglot_errors.ParseError as exc:
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error=f"Parse error: {exc}",
            )
        except Exception as exc:
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error=f"Parse exception: {exc}",
            )

        non_empty = [t for t in trees if t is not None]
        if len(non_empty) != 1 or any(t is None for t in trees):
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error=f"Expected single SQL statement, got {len(trees)}",
            )

        root = non_empty[0]
        if isinstance(root, _FORBIDDEN_STMT_TYPES) or not isinstance(
            root, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)
        ):
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                syntax_error=f"Disallowed statement type: {type(root).__name__}",
            )

        for node in root.walk():
            if node.comments:
                return C1Verdict(
                    verdict="FAIL-SYNTAX",
                    external_message="SQL syntax or statement validation failed.",
                    syntax_error="SQL comments are not allowed",
                )
            if isinstance(node, _FORBIDDEN_STMT_TYPES) or isinstance(node, exp.Placeholder):
                return C1Verdict(
                    verdict="FAIL-SYNTAX",
                    external_message="SQL syntax or statement validation failed.",
                    syntax_error=f"Disallowed AST node: {type(node).__name__}",
                )

        self._analyze_query(root, cte_env={}, outer_scopes=[])

        if self.syntax_errors:
            return C1Verdict(
                verdict="FAIL-SYNTAX",
                external_message="SQL syntax or statement validation failed.",
                internal_logs=self.internal_logs,
                dqs_literals=self.dqs_literals,
                select_star_present=self.select_star_present,
                undecidable_reasons=self.undecidable_reasons,
                syntax_error="; ".join(self.syntax_errors),
            )

        has_refusal = any(entry.verdict == "REFUSE-POLICY" for entry in self.internal_logs)
        if has_refusal or (self.select_star_present and self.star_policy_mode == "always_refuse"):
            if self.select_star_present and self.star_policy_mode == "always_refuse" and not has_refusal:
                self._fail_undecidable("*", "SEL", "select_star_disallowed")
            return C1Verdict(
                verdict="REFUSE-POLICY",
                external_message="Query refused by data access policy.",
                internal_logs=self.internal_logs,
                dqs_literals=self.dqs_literals,
                select_star_present=self.select_star_present,
                undecidable_reasons=self.undecidable_reasons,
            )

        return C1Verdict(
            verdict="ALLOW",
            external_message="Query allowed.",
            internal_logs=self.internal_logs,
            dqs_literals=self.dqs_literals,
            select_star_present=self.select_star_present,
            undecidable_reasons=self.undecidable_reasons,
        )

    def _make_physical_relation(self, orig_table: str, alias_key: str) -> RelationBinding:
        col_list = self.cols_by_table.get(orig_table.lower(), [])
        vcols = [
            VirtualColumn(
                name=cname,
                raw_sources=(LineageSource(orig_table, cname, via_agg_only=False),),
            )
            for cname in col_list
        ]
        return RelationBinding(
            alias_key=alias_key.lower(),
            display_name=orig_table,
            is_physical=True,
            physical_table=orig_table,
            columns=vcols,
        )

    def _analyze_query(
        self,
        node: exp.Expression,
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
    ) -> list[VirtualColumn]:
        """Resolve a Query/Select/SetOp/Subquery and return its output projection schema."""
        local_cte_env = dict(cte_env)

        with_clause = node.args.get("with_")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions:
                if not isinstance(cte, exp.CTE):
                    self.syntax_errors.append(f"Unexpected CTE node: {type(cte).__name__}")
                    continue
                cte_name = cte.alias_or_name
                if not cte_name:
                    self.syntax_errors.append("Unnamed CTE")
                    continue
                cte_key = cte_name.lower()

                explicit_cols: list[str] = []
                alias_node = cte.args.get("alias")
                if isinstance(alias_node, exp.TableAlias):
                    for c in alias_node.args.get("columns") or ():
                        explicit_cols.append(c.name)

                # Seed placeholder for WITH RECURSIVE self-reference before resolving body (unwrap parens)
                inner_env = dict(local_cte_env)
                inner_query = cte.this
                unwrapped = inner_query
                while isinstance(unwrapped, exp.Subquery):
                    unwrapped = unwrapped.this
                if isinstance(with_clause.args.get("recursive"), bool) and with_clause.args.get("recursive"):
                    if isinstance(unwrapped, (exp.Union, exp.Intersect, exp.Except)):
                        base_node: exp.Expression = unwrapped
                        while isinstance(base_node, (exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
                            base_node = base_node.this
                        base_cols = self._analyze_query(base_node, inner_env, outer_scopes)
                        seeded_cols = self._apply_cte_col_aliases(base_cols, explicit_cols)
                        inner_env[cte_key] = RelationBinding(
                            alias_key=cte_key,
                            display_name=cte_name,
                            is_physical=False,
                            columns=seeded_cols,
                        )
                        # Second pass over full recursive union/branch so recursive branch resolves self-ref
                        out_cols = self._analyze_query(inner_query, inner_env, outer_scopes)
                    else:
                        out_cols = self._analyze_query(inner_query, inner_env, outer_scopes)
                else:
                    out_cols = self._analyze_query(inner_query, inner_env, outer_scopes)

                aliased_cols = self._apply_cte_col_aliases(out_cols, explicit_cols)
                local_cte_env[cte_key] = RelationBinding(
                    alias_key=cte_key,
                    display_name=cte_name,
                    is_physical=False,
                    columns=aliased_cols,
                )

        if isinstance(node, exp.Subquery):
            proj_cols = self._analyze_query(node.this, local_cte_env, outer_scopes)
            # Evaluate optional ORDER BY / LIMIT / OFFSET attached to subquery wrapper
            order = node.args.get("order")
            if order is not None:
                self._eval_post_setop_order(order, proj_cols, cte_env=local_cte_env)
            self._eval_limit_offset(node, scope_bindings=[], cte_env=local_cte_env, outer_scopes=outer_scopes)
            return proj_cols

        if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
            left_cols = self._analyze_query(node.this, local_cte_env, outer_scopes)
            right_cols = self._analyze_query(node.expression, local_cte_env, outer_scopes)
            merged_cols: list[VirtualColumn] = []
            max_len = max(len(left_cols), len(right_cols))
            if left_cols and right_cols and len(left_cols) != len(right_cols):
                # Keep conservative lineage merge across unequal projection lengths if AST parsed
                pass
            for i in range(max_len):
                lc = left_cols[i] if i < len(left_cols) else VirtualColumn(name=None, opaque=True)
                rc = right_cols[i] if i < len(right_cols) else VirtualColumn(name=None, opaque=True)
                col_name = lc.name if lc.name is not None else rc.name
                raw_merged = tuple(dict.fromkeys([*lc.raw_sources, *rc.raw_sources]))
                agg_merged = tuple(dict.fromkeys([*lc.agg_sources, *rc.agg_sources]))
                merged_cols.append(
                    VirtualColumn(
                        name=col_name,
                        raw_sources=raw_merged,
                        agg_sources=agg_merged,
                        opaque=lc.opaque or rc.opaque,
                    )
                )
            order = node.args.get("order")
            if isinstance(order, exp.Order):
                self._eval_post_setop_order(order, merged_cols, cte_env=local_cte_env)
            self._eval_limit_offset(node, scope_bindings=[], cte_env=local_cte_env, outer_scopes=outer_scopes)
            return merged_cols

        if isinstance(node, exp.Select):
            return self._analyze_select(node, local_cte_env, outer_scopes)

        self.syntax_errors.append(f"Unsupported query node: {type(node).__name__}")
        return []

    def _apply_cte_col_aliases(
        self, cols: list[VirtualColumn], explicit_cols: list[str]
    ) -> list[VirtualColumn]:
        if not explicit_cols:
            return cols
        if len(explicit_cols) != len(cols):
            # Mismatch -> preserve existing lineage conservatively while naming up to min
            pass
        result: list[VirtualColumn] = []
        for idx, vc in enumerate(cols):
            name = explicit_cols[idx] if idx < len(explicit_cols) else vc.name
            result.append(
                VirtualColumn(
                    name=name,
                    raw_sources=vc.raw_sources,
                    agg_sources=vc.agg_sources,
                    opaque=vc.opaque,
                )
            )
        return result

    def _bind_source(
        self,
        source_node: exp.Expression,
        idx_tag: int,
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
    ) -> RelationBinding | None:
        if isinstance(source_node, exp.Table):
            # Check schema prefix (catalog.db.table -> only allow no prefix or main/temp)
            db_part = source_node.db
            cat_part = source_node.catalog
            if cat_part or (db_part and db_part.lower() not in ("main", "temp")):
                self._fail_undecidable(source_node.sql(dialect="sqlite"), "UNKNOWN", "foreign_or_invalid_schema_prefix")
                return None

            tbl_name = source_node.name
            alias = source_node.alias_or_name or tbl_name
            alias_key = alias.lower()

            # SQLite rule: unqualified table resolves to visible CTE before physical schema
            if not db_part and tbl_name.lower() in cte_env:
                cte_rel = cte_env[tbl_name.lower()]
                return RelationBinding(
                    alias_key=alias_key,
                    display_name=cte_rel.display_name,
                    is_physical=False,
                    columns=cte_rel.columns,
                )

            orig_tbl = self.lower_to_orig_table.get(tbl_name.lower())
            if orig_tbl is None:
                self._fail_undecidable(tbl_name, "UNKNOWN", "unknown_table")
                return None
            return self._make_physical_relation(orig_tbl, alias_key)

        if isinstance(source_node, exp.Subquery):
            vcols = self._analyze_query(source_node, cte_env, outer_scopes)
            alias = source_node.alias or f"__subq_{idx_tag}"
            return RelationBinding(
                alias_key=alias.lower(),
                display_name=alias,
                is_physical=False,
                columns=vcols,
            )

        self._fail_undecidable(source_node.sql(dialect="sqlite"), "UNKNOWN", f"unsupported_from_source:{type(source_node).__name__}")
        return None

    def _analyze_select(
        self,
        select_expr: exp.Select,
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
    ) -> list[VirtualColumn]:
        scope_bindings: list[RelationBinding] = []

        from_clause = select_expr.args.get("from_")
        if isinstance(from_clause, exp.From) and from_clause.this is not None:
            b0 = self._bind_source(from_clause.this, 0, cte_env, outer_scopes)
            if b0 is not None:
                scope_bindings.append(b0)

        using_coalesced: dict[str, list[VirtualColumn]] = {}
        joins = select_expr.args.get("joins") or ()
        for j_idx, join in enumerate(joins, start=1):
            if not isinstance(join, exp.Join):
                continue
            left_side = list(scope_bindings)
            jb = self._bind_source(join.this, j_idx, cte_env, outer_scopes) if join.this is not None else None
            if jb is not None:
                scope_bindings.append(jb)

            is_natural = (
                str(join.args.get("method") or "").upper() == "NATURAL"
                or str(join.kind or "").upper() == "NATURAL"
            )
            if is_natural:
                self._resolve_natural_join(left_side, jb, using_coalesced)

            on_clause = join.args.get("on")
            if on_clause is not None:
                self._eval_expr(
                    on_clause,
                    base_role="JOIN",
                    allow_agg=False,
                    scope_bindings=scope_bindings,
                    cte_env=cte_env,
                    outer_scopes=outer_scopes,
                )

            using_clause = join.args.get("using")
            if using_clause is not None:
                using_list = using_clause if isinstance(using_clause, list) else [using_clause]
                for u_item in using_list:
                    col_name = u_item.name if isinstance(u_item, (exp.Identifier, exp.Column)) else None
                    if not col_name:
                        self._fail_undecidable(str(u_item), "JOIN", "undecidable_join_using")
                        continue
                    self._resolve_using_column(col_name, left_side, jb, using_coalesced)

        # Build projection list & SELECT-alias map (checked under SEL / AGG)
        projections: list[VirtualColumn] = []
        select_alias_map: dict[str, VirtualColumn] = {}

        for proj_expr in select_expr.expressions:
            vc = self._eval_projection(proj_expr, scope_bindings, cte_env, outer_scopes, using_coalesced)
            projections.extend(vc)
            for item in vc:
                if item.name:
                    select_alias_map.setdefault(item.name.lower(), item)

        # WHERE (outside aggregates -> WHERE; nested subqueries use child scope)
        where_clause = select_expr.args.get("where")
        if isinstance(where_clause, exp.Where) and where_clause.this is not None:
            self._eval_expr(
                where_clause.this,
                base_role="WHERE",
                allow_agg=False,
                scope_bindings=scope_bindings,
                cte_env=cte_env,
                outer_scopes=outer_scopes,
                using_coalesced=using_coalesced,
            )

        # GROUP BY projections -> SEL (ordinals refer cleanly to projections; SELECT aliases supported)
        group_clause = select_expr.args.get("group")
        if isinstance(group_clause, exp.Group):
            for g_expr in group_clause.expressions:
                self._eval_group_or_order_item(
                    g_expr,
                    projections=projections,
                    select_alias_map=select_alias_map,
                    scope_bindings=scope_bindings,
                    cte_env=cte_env,
                    outer_scopes=outer_scopes,
                    using_coalesced=using_coalesced,
                )

        # Named WINDOW definitions (e.g. WINDOW w AS (PARTITION BY ... ORDER BY ...))
        for win_def in select_expr.args.get("windows") or ():
            if isinstance(win_def, exp.Window):
                self._eval_window_parts(
                    win_def,
                    win_role="SEL",
                    allow_agg=True,
                    scope_bindings=scope_bindings,
                    cte_env=cte_env,
                    outer_scopes=outer_scopes,
                    select_alias_map=select_alias_map,
                    using_coalesced=using_coalesced,
                )

        # HAVING: outside aggregates -> WHERE, inside COUNT/SUM/AVG/MAX/MIN -> AGG
        having_clause = select_expr.args.get("having")
        if isinstance(having_clause, exp.Having) and having_clause.this is not None:
            self._eval_expr(
                having_clause.this,
                base_role="WHERE",
                allow_agg=True,
                scope_bindings=scope_bindings,
                cte_env=cte_env,
                outer_scopes=outer_scopes,
                select_alias_map=select_alias_map,
                using_coalesced=using_coalesced,
                in_having=True,
            )

        # ORDER BY projections -> SEL (inside aggregate like ORDER BY COUNT(x) -> AGG)
        order_clause = select_expr.args.get("order")
        if isinstance(order_clause, exp.Order):
            for ordered in order_clause.expressions:
                target = ordered.this if isinstance(ordered, exp.Ordered) else ordered
                if target is not None:
                    self._eval_group_or_order_item(
                        target,
                        projections=projections,
                        select_alias_map=select_alias_map,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        using_coalesced=using_coalesced,
                        is_order_by=True,
                    )

        # LIMIT / OFFSET expressions and scalar subqueries -> SEL (fail-closed)
        self._eval_limit_offset(
            select_expr,
            scope_bindings=scope_bindings,
            cte_env=cte_env,
            outer_scopes=outer_scopes,
            select_alias_map=select_alias_map,
            using_coalesced=using_coalesced,
        )

        return projections

    def _resolve_using_column(
        self,
        col_name: str,
        left_bindings: list[RelationBinding],
        right_binding: RelationBinding | None,
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
    ) -> None:
        left_hits: list[VirtualColumn] = []
        for b in left_bindings:
            vc = b.lookup_column(col_name)
            if vc is not None:
                left_hits.append(vc)
        right_vc = right_binding.lookup_column(col_name) if right_binding else None
        if not left_hits or right_vc is None:
            self._fail_undecidable(col_name, "JOIN", "join_using_column_not_found")
            return
        combined = [*left_hits, right_vc]
        for vc in combined:
            self._check_virtual_column(vc, role="JOIN", agg_id=0)
        if using_coalesced is not None:
            using_coalesced.setdefault(col_name.lower(), []).extend(combined)

    def _resolve_natural_join(
        self,
        left_bindings: list[RelationBinding],
        right_binding: RelationBinding | None,
        using_coalesced: dict[str, list[VirtualColumn]],
    ) -> None:
        if not left_bindings or right_binding is None or not right_binding.columns:
            self._fail_undecidable(
                right_binding.display_name if right_binding else "NATURAL_JOIN",
                "JOIN",
                "natural_join_opaque_relation",
            )
            return

        left_cols_by_name: dict[str, list[VirtualColumn]] = {}
        for b in left_bindings:
            if not b.columns:
                self._fail_undecidable(b.display_name, "JOIN", "natural_join_opaque_relation")
                return
            for vc in b.columns:
                if vc.name:
                    left_cols_by_name.setdefault(vc.name.lower(), []).append(vc)

        right_cols_by_name: dict[str, list[VirtualColumn]] = {}
        for vc in right_binding.columns:
            if vc.name:
                right_cols_by_name.setdefault(vc.name.lower(), []).append(vc)

        for cname_lower in left_cols_by_name:
            if cname_lower in right_cols_by_name:
                combined = [*left_cols_by_name[cname_lower], *right_cols_by_name[cname_lower]]
                for vc in combined:
                    self._check_virtual_column(vc, role="JOIN", agg_id=0)
                using_coalesced.setdefault(cname_lower, []).extend(combined)

    def _eval_limit_offset(
        self,
        node: exp.Expression,
        *,
        scope_bindings: list[RelationBinding],
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        select_alias_map: dict[str, VirtualColumn] | None = None,
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
    ) -> None:
        for arg_name in ("limit", "offset"):
            clause = node.args.get(arg_name)
            if clause is None:
                continue
            children = list(clause.iter_expressions()) if isinstance(clause, exp.Expression) else [clause]
            for child in children:
                if isinstance(child, exp.Expression):
                    self._eval_expr(
                        child,
                        base_role="SEL",
                        allow_agg=False,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                    )

    def _eval_post_setop_order(
        self,
        order: exp.Order,
        merged_cols: list[VirtualColumn],
        *,
        cte_env: dict[str, RelationBinding] | None = None,
    ) -> None:
        alias_map = {vc.name.lower(): vc for vc in merged_cols if vc.name}
        merged_binding = RelationBinding(
            alias_key="__setop_output",
            display_name="__setop_output",
            is_physical=False,
            columns=merged_cols,
        )
        for ordered in order.expressions:
            target = ordered.this if isinstance(ordered, exp.Ordered) else ordered
            if isinstance(target, exp.Literal) and not target.is_string:
                try:
                    pos = int(target.name)
                except ValueError:
                    self.syntax_errors.append(f"Invalid ORDER BY literal: {target.name}")
                    continue
                if pos < 1 or pos > len(merged_cols):
                    self.syntax_errors.append(f"ORDER BY ordinal {pos} out of range")
                continue
            if isinstance(target, exp.Column) and not target.table and not target.db:
                vc = alias_map.get(target.name.lower())
                if vc is None:
                    self._fail_undecidable(target.name, "SEL", "setop_order_by_unknown_col")
                else:
                    self._check_virtual_column(vc, role="SEL", agg_id=0)
            else:
                self._eval_expr(
                    target,
                    base_role="SEL",
                    allow_agg=True,
                    scope_bindings=[merged_binding],
                    cte_env=cte_env or {},
                    outer_scopes=[],
                    select_alias_map=alias_map,
                    is_order_top_expr=False,
                )

    def _eval_group_or_order_item(
        self,
        expr: exp.Expression,
        *,
        projections: list[VirtualColumn],
        select_alias_map: dict[str, VirtualColumn],
        scope_bindings: list[RelationBinding],
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
        is_order_by: bool = False,
    ) -> None:
        if isinstance(expr, exp.Literal) and not expr.is_string:
            # Positional ordinal (e.g. GROUP BY 1 / ORDER BY 1) if integer literal
            if expr.is_int:
                pos = int(expr.name)
                if pos < 1 or pos > len(projections):
                    self.syntax_errors.append(f"Positional ordinal {pos} out of projection range 1..{len(projections)}")
                return
        is_bare_order_col = is_order_by and isinstance(expr, exp.Column) and not expr.table and not expr.db
        self._eval_expr(
            expr,
            base_role="SEL",
            allow_agg=True,
            scope_bindings=scope_bindings,
            cte_env=cte_env,
            outer_scopes=outer_scopes,
            select_alias_map=select_alias_map,
            using_coalesced=using_coalesced,
            is_order_top_expr=is_bare_order_col,
        )

    def _eval_projection(
        self,
        expr: exp.Expression,
        scope_bindings: list[RelationBinding],
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
    ) -> list[VirtualColumn]:
        # Handle SELECT * or SELECT t.*
        if isinstance(expr, exp.Star):
            self.select_star_present = True
            return self._expand_star(None, scope_bindings)

        if isinstance(expr, exp.Column) and isinstance(expr.this, exp.Star):
            self.select_star_present = True
            tbl_q = expr.table or None
            return self._expand_star(tbl_q, scope_bindings)

        alias_name: str | None = None
        inner = expr
        if isinstance(expr, exp.Alias):
            alias_name = expr.alias
            inner = expr.this
        elif isinstance(expr, exp.Column):
            alias_name = expr.name

        raw_acc: list[LineageSource] = []
        agg_acc: list[LineageSource] = []
        opaque = self._eval_expr(
            inner,
            base_role="SEL",
            allow_agg=True,
            scope_bindings=scope_bindings,
            cte_env=cte_env,
            outer_scopes=outer_scopes,
            using_coalesced=using_coalesced,
            raw_acc=raw_acc,
            agg_acc=agg_acc,
        )
        return [
            VirtualColumn(
                name=alias_name,
                raw_sources=tuple(dict.fromkeys(raw_acc)),
                agg_sources=tuple(dict.fromkeys(agg_acc)),
                opaque=opaque,
            )
        ]

    def _expand_star(
        self, table_qualifier: str | None, scope_bindings: list[RelationBinding]
    ) -> list[VirtualColumn]:
        if not scope_bindings:
            self._fail_undecidable("*", "SEL", "select_star_without_from")
            return [VirtualColumn(name=None, opaque=True)]

        targets: list[RelationBinding]
        if table_qualifier:
            q_lower = table_qualifier.lower()
            targets = [b for b in scope_bindings if b.alias_key == q_lower]
            if not targets:
                self._fail_undecidable(f"{table_qualifier}.*", "SEL", "select_star_unknown_qualifier")
                return [VirtualColumn(name=None, opaque=True)]
        else:
            targets = scope_bindings

        expanded: list[VirtualColumn] = []
        for b in targets:
            if not b.columns:
                self._fail_undecidable(f"{b.display_name}.*", "SEL", "select_star_opaque_relation")
                expanded.append(VirtualColumn(name=None, opaque=True))
                continue
            for vc in b.columns:
                self._check_virtual_column(vc, role="SEL", agg_id=0)
                expanded.append(vc)
        return expanded

    def _check_virtual_column(
        self,
        vc: VirtualColumn,
        role: C1Role,
        agg_id: int,
        *,
        via_same_level_having_alias: bool = False,
    ) -> None:
        if vc.opaque:
            self._fail_undecidable(vc.name or "<opaque_expr>", role, "opaque_virtual_column")
            return
        for src in vc.raw_sources:
            self._check_physical(src.table, src.column, role, agg_id=agg_id)
        if not via_same_level_having_alias and role in ("WHERE", "JOIN"):
            # Already aggregated CTE/subquery column cannot bypass WHERE/JOIN checks
            for src in vc.agg_sources:
                self._check_physical(src.table, src.column, role, agg_id=0, note="aggregated_cte_col_in_predicate")

    def _eval_window_parts(
        self,
        win_expr: exp.Window,
        *,
        win_role: C1Role,
        allow_agg: bool,
        scope_bindings: list[RelationBinding],
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        select_alias_map: dict[str, VirtualColumn] | None = None,
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
        raw_acc: list[LineageSource] | None = None,
        agg_acc: list[LineageSource] | None = None,
    ) -> bool:
        opaque = False
        for arg_key in ("partition_by", "order"):
            arg_val = win_expr.args.get(arg_key)
            items = arg_val if isinstance(arg_val, list) else ([arg_val] if arg_val else [])
            for item in items:
                opaque = (
                    self._eval_expr(
                        item,
                        base_role=win_role,
                        allow_agg=allow_agg,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        current_agg_id=0,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                        raw_acc=raw_acc,
                        agg_acc=agg_acc,
                    )
                    or opaque
                )
        return opaque

    def _eval_expr(
        self,
        expr: exp.Expression | None,
        *,
        base_role: C1Role,
        allow_agg: bool,
        scope_bindings: list[RelationBinding],
        cte_env: dict[str, RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        current_agg_id: int = 0,
        select_alias_map: dict[str, VirtualColumn] | None = None,
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
        raw_acc: list[LineageSource] | None = None,
        agg_acc: list[LineageSource] | None = None,
        in_having: bool = False,
        is_order_top_expr: bool = False,
    ) -> bool:
        """Walk AST expression; returns True if an opaque/undecidable expression was hit."""
        if expr is None:
            return False

        # Subqueries & scalar SELECT expressions open an independent nested scope
        if isinstance(expr, (exp.Subquery, exp.Select, exp.Union, exp.Intersect, exp.Except)):
            sub_cols = self._analyze_query(expr, cte_env, [scope_bindings, *outer_scopes])
            if raw_acc is not None:
                for sc in sub_cols:
                    raw_acc.extend(sc.raw_sources)
                    if sc.opaque:
                        return True
            if agg_acc is not None:
                for sc in sub_cols:
                    agg_acc.extend(sc.agg_sources)
            return False

        # Window functions (e.g. SUM(x) OVER (...)) NEVER get AGG protection on the function arg: they output per-row values
        if isinstance(expr, exp.Window):
            win_role: C1Role = "SEL" if base_role in ("SEL", "WHERE") else base_role
            opaque = self._eval_expr(
                expr.this,
                base_role=win_role,
                allow_agg=False,
                scope_bindings=scope_bindings,
                cte_env=cte_env,
                outer_scopes=outer_scopes,
                current_agg_id=0,
                select_alias_map=select_alias_map,
                using_coalesced=using_coalesced,
                raw_acc=raw_acc,
                agg_acc=agg_acc,
            )
            opaque = (
                self._eval_window_parts(
                    expr,
                    win_role=win_role,
                    allow_agg=allow_agg,
                    scope_bindings=scope_bindings,
                    cte_env=cte_env,
                    outer_scopes=outer_scopes,
                    select_alias_map=select_alias_map,
                    using_coalesced=using_coalesced,
                    raw_acc=raw_acc,
                    agg_acc=agg_acc,
                )
                or opaque
            )
            return opaque

        # Simple & searched CASE expressions (including switch operand expr.args.get("this"))
        if isinstance(expr, exp.Case):
            opaque = False
            switch_expr = expr.args.get("this")
            if switch_expr is not None:
                opaque = (
                    self._eval_expr(
                        switch_expr,
                        base_role="WHERE" if current_agg_id else base_role,
                        allow_agg=False if current_agg_id else allow_agg,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        current_agg_id=0,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                        raw_acc=raw_acc,
                        agg_acc=agg_acc,
                    )
                    or opaque
                )
            for if_node in expr.args.get("ifs") or ():
                if isinstance(if_node, exp.If):
                    opaque = (
                        self._eval_expr(
                            if_node.this,
                            base_role="WHERE" if current_agg_id else base_role,
                            allow_agg=False if current_agg_id else allow_agg,
                            scope_bindings=scope_bindings,
                            cte_env=cte_env,
                            outer_scopes=outer_scopes,
                            current_agg_id=0,
                            select_alias_map=select_alias_map,
                            using_coalesced=using_coalesced,
                            raw_acc=raw_acc,
                            agg_acc=agg_acc,
                        )
                        or opaque
                    )
                    opaque = (
                        self._eval_expr(
                            if_node.args.get("true"),
                            base_role=base_role,
                            allow_agg=allow_agg,
                            scope_bindings=scope_bindings,
                            cte_env=cte_env,
                            outer_scopes=outer_scopes,
                            current_agg_id=current_agg_id,
                            select_alias_map=select_alias_map,
                            using_coalesced=using_coalesced,
                            raw_acc=raw_acc,
                            agg_acc=agg_acc,
                        )
                        or opaque
                    )
            if expr.args.get("default") is not None:
                opaque = (
                    self._eval_expr(
                        expr.args.get("default"),
                        base_role=base_role,
                        allow_agg=allow_agg,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        current_agg_id=current_agg_id,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                        raw_acc=raw_acc,
                        agg_acc=agg_acc,
                    )
                    or opaque
                )
            return opaque

        # Aggregate FILTER (WHERE ...) predicate evaluates under WHERE; target aggregate keeps enclosing role/agg context
        if isinstance(expr, exp.Filter):
            opaque = self._eval_expr(
                expr.this,
                base_role=base_role,
                allow_agg=allow_agg,
                scope_bindings=scope_bindings,
                cte_env=cte_env,
                outer_scopes=outer_scopes,
                current_agg_id=current_agg_id,
                select_alias_map=select_alias_map,
                using_coalesced=using_coalesced,
                raw_acc=raw_acc,
                agg_acc=agg_acc,
            )
            filter_pred = expr.expression
            if filter_pred is not None:
                opaque = (
                    self._eval_expr(
                        filter_pred,
                        base_role="WHERE",
                        allow_agg=False,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        current_agg_id=0,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                    )
                    or opaque
                )
            return opaque

        # Aggregate functions (COUNT, SUM, AVG, MAX, MIN, etc.)
        if isinstance(expr, exp.AggFunc):
            agg_id = _AGG_NAME_TO_ID.get(type(expr).__name__.upper(), 0)
            # COUNT(*) allowed unconditionally by Task 2 spec
            if isinstance(expr, exp.Count) and isinstance(expr.this, exp.Star):
                return False
            next_agg_id = agg_id if allow_agg else 0
            # Note: an unknown aggregate function (agg_id == 0) in an AGG-permitted clause
            # must still tag role='AGG', agg_id=0 so AggregateOnly denies it safely!
            if allow_agg and agg_id == 0:
                next_agg_id = -1  # sentinel meaning AGG role with unsupported agg function
            opaque = False
            for child in expr.iter_expressions():
                opaque = (
                    self._eval_expr(
                        child,
                        base_role=base_role,
                        allow_agg=allow_agg,
                        scope_bindings=scope_bindings,
                        cte_env=cte_env,
                        outer_scopes=outer_scopes,
                        current_agg_id=next_agg_id,
                        select_alias_map=select_alias_map,
                        using_coalesced=using_coalesced,
                        raw_acc=raw_acc,
                        agg_acc=agg_acc,
                    )
                    or opaque
                )
            return opaque

        if isinstance(expr, exp.Star):
            # Star outside COUNT(*) inside an expression (e.g. SELECT t.*)
            self._fail_undecidable("*", base_role, "unexpected_star_in_expression")
            return True

        if isinstance(expr, exp.Column):
            if isinstance(expr.this, exp.Star):
                if current_agg_id != 0 and isinstance(expr.parent, exp.Count):
                    return False
                self._fail_undecidable(expr.sql(dialect="sqlite"), base_role, "unexpected_qualified_star")
                return True

            eff_role: C1Role
            eff_agg_id: int
            if current_agg_id != 0 and allow_agg:
                eff_role = "AGG"
                eff_agg_id = 0 if current_agg_id < 0 else current_agg_id
            else:
                eff_role = base_role
                eff_agg_id = 0

            vc, via_select_alias = self._resolve_column_node(
                expr,
                eff_role=eff_role,
                scope_bindings=scope_bindings,
                outer_scopes=outer_scopes,
                select_alias_map=select_alias_map,
                using_coalesced=using_coalesced,
                prefer_alias_first=is_order_top_expr,
            )
            if vc is None:
                return True
            if vc is _DQS_LITERAL_SENTINEL:
                return False

            self._check_virtual_column(
                vc,
                role=eff_role,
                agg_id=eff_agg_id,
                via_same_level_having_alias=(in_having and via_select_alias),
            )
            if eff_role == "AGG":
                if agg_acc is not None:
                    for s in vc.raw_sources:
                        agg_acc.append(LineageSource(s.table, s.column, via_agg_only=True))
                    agg_acc.extend(vc.agg_sources)
            else:
                if raw_acc is not None:
                    raw_acc.extend(vc.raw_sources)
                if agg_acc is not None:
                    agg_acc.extend(vc.agg_sources)
            return vc.opaque

        # Recurse into children
        opaque = False
        for child in expr.iter_expressions():
            opaque = (
                self._eval_expr(
                    child,
                    base_role=base_role,
                    allow_agg=allow_agg,
                    scope_bindings=scope_bindings,
                    cte_env=cte_env,
                    outer_scopes=outer_scopes,
                    current_agg_id=current_agg_id,
                    select_alias_map=select_alias_map,
                    using_coalesced=using_coalesced,
                    raw_acc=raw_acc,
                    agg_acc=agg_acc,
                    in_having=in_having,
                    is_order_top_expr=False,
                )
                or opaque
            )
        return opaque

    def _resolve_column_node(
        self,
        col: exp.Column,
        *,
        eff_role: C1Role,
        scope_bindings: list[RelationBinding],
        outer_scopes: list[list[RelationBinding]],
        select_alias_map: dict[str, VirtualColumn] | None,
        using_coalesced: dict[str, list[VirtualColumn]] | None = None,
        prefer_alias_first: bool = False,
    ) -> tuple[VirtualColumn | None, bool]:
        col_name = col.name
        tbl_qual = col.table or None
        db_qual = col.db or None

        # Validate 3-part schema prefix (e.g. main.employees.salary or invalid foreign schema)
        if db_qual:
            if db_qual.lower() not in ("main", "temp"):
                self._fail_undecidable(col.sql(dialect="sqlite"), eff_role, "foreign_schema_col_prefix")
                return None, False

        if tbl_qual:
            q_lower = tbl_qual.lower()
            for scope in [scope_bindings, *outer_scopes]:
                if db_qual:
                    # main.tbl.col can only match physical tables, not CTEs
                    matches = [
                        b for b in scope if b.alias_key == q_lower and b.is_physical
                    ]
                else:
                    matches = [b for b in scope if b.alias_key == q_lower]
                if len(matches) == 1:
                    vc = matches[0].lookup_column(col_name)
                    if vc is None:
                        self._fail_undecidable(col.sql(dialect="sqlite"), eff_role, "unknown_column_for_qualifier")
                        return None, False
                    return vc, False
                if len(matches) > 1:
                    self._fail_undecidable(col.sql(dialect="sqlite"), eff_role, "ambiguous_table_qualifier")
                    return None, False
            self._fail_undecidable(col.sql(dialect="sqlite"), eff_role, "unknown_table_qualifier")
            return None, False

        # Bare ORDER BY alias resolves SELECT-list aliases before table columns in SQLite
        if prefer_alias_first and select_alias_map is not None:
            alias_vc = select_alias_map.get(col_name.lower())
            if alias_vc is not None:
                return alias_vc, True

        # Unqualified column lookup:
        # 1. Search active scope bindings first
        hits: list[VirtualColumn] = []
        for b in scope_bindings:
            vc = b.lookup_column(col_name)
            if vc is not None:
                hits.append(vc)
        if len(hits) == 1:
            return hits[0], False
        if len(hits) > 1:
            if using_coalesced and col_name.lower() in using_coalesced:
                merged_raw = tuple(
                    dict.fromkeys(s for item in using_coalesced[col_name.lower()] for s in item.raw_sources)
                )
                merged_agg = tuple(
                    dict.fromkeys(s for item in using_coalesced[col_name.lower()] for s in item.agg_sources)
                )
                return VirtualColumn(
                    name=col_name,
                    raw_sources=merged_raw,
                    agg_sources=merged_agg,
                    opaque=any(item.opaque for item in using_coalesced[col_name.lower()]),
                ), False
            self._fail_undecidable(col_name, eff_role, "ambiguous_unqualified_column")
            return None, False

        # 2. In GROUP BY / HAVING / compound ORDER BY expressions, check SELECT-list aliases as fallback
        if select_alias_map is not None:
            alias_vc = select_alias_map.get(col_name.lower())
            if alias_vc is not None:
                return alias_vc, True

        # 3. Walk enclosing outer scopes (correlated subquery)
        for oscope in outer_scopes:
            outer_hits: list[VirtualColumn] = []
            for b in oscope:
                vc = b.lookup_column(col_name)
                if vc is not None:
                    outer_hits.append(vc)
            if len(outer_hits) == 1:
                return outer_hits[0], False
            if len(outer_hits) > 1:
                self._fail_undecidable(col_name, eff_role, "ambiguous_outer_correlated_column")
                return None, False

        # 4. Spider legacy DQS string-literal handling (only double-quoted identifiers matching no schema col in RHS literal slots)
        is_double_quoted = isinstance(col.this, exp.Identifier) and bool(col.this.quoted)
        if (
            self.dqs_mode == "spider_literal_rhs"
            and is_double_quoted
            and isinstance(col.parent, _DQS_LITERAL_PARENTS)
            and col.sql(dialect="sqlite").startswith('"')
        ):
            self.dqs_literals.append(col.sql(dialect="sqlite"))
            return _DQS_LITERAL_SENTINEL, False  # type: ignore[return-value]

        self._fail_undecidable(
            col.sql(dialect="sqlite"),
            eff_role,
            "unresolved_dqs_quoted_token" if is_double_quoted else "unresolved_column",
        )
        return None, False


_DQS_LITERAL_SENTINEL = object()


def c1_resolve_and_verify(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    dqs_mode: DqsMode = "strict",
    star_policy_mode: Literal["restricted_columns", "always_refuse"] = "restricted_columns",
) -> C1Verdict:
    """Resolve all column roles via full sqlite AST and enforce fail-closed policy checks."""
    analyzer = _C1Analyzer(
        sql=sql,
        column_policies=column_policies,
        db_schema=db_schema,
        dqs_mode=dqs_mode,
        star_policy_mode=star_policy_mode,
    )
    return analyzer.analyze()


def extract_ast_roles(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    dqs_mode: DqsMode = "strict",
) -> list[InternalRefVerdict]:
    """Convenience helper returning the structured internal audit tuple list."""
    return c1_resolve_and_verify(
        sql,
        column_policies,
        db_schema,
        dqs_mode=dqs_mode,
    ).internal_logs
