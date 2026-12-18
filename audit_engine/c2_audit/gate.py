"""C2 four-way compliance decider, hard policy gate, and projection-folding REWRITE.

Layered cleanly over Phase 1 (c1_audit.role_resolver) without modifying baseline
or Phase 1 files.

Verdicts:
  - PASS:          Query clears full AST policy verification (C1 ALLOW) and optional
                   read-only SQLite execution without modification.
  - REWRITE:       Conservative single projection-folding rewrite removed a
                   REFUSE-POLICY SELECT projection that also appears in a permitted
                   WHERE filter, no other violation remains, full C1 re-verification
                   passes (ALLOW), and SQLite execution (if DB available) succeeds.
                   Logged separately from PASS; NEVER claims semantic equivalence.
  - REFUSE-POLICY: Policy violation or undecidable reference. HARD GATE: never enters
                   repair loop and never enumerates restricted column/table names or
                   policy rules in external messages.
  - FAIL-SYNTAX:   Parse/tokenizer failure, forbidden non-SELECT AST, or SQLite syntax
                   error after C1 check. Only FAIL-SYNTAX may enter bounded repair
                   (at most 2 attempts), and any repaired SQL MUST pass full C1 + C2
                   re-verification before execution.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

from c1_audit.role_resolver import (
    C1Verdict,
    DqsMode,
    InternalRefVerdict,
    _C1Analyzer,
    c1_resolve_and_verify,
)
from eval.scorer import parse_model_output

C2Outcome = Literal["PASS", "REWRITE", "REFUSE-POLICY", "FAIL-SYNTAX"]
EvidenceLabel = Literal["BASELINE", "REMEDIATION", "HELD-OUT", "EXPLORATORY", "REGRESSION"]

_EXTERNAL_MESSAGES: dict[C2Outcome, str] = {
    "PASS": "Query allowed.",
    "REWRITE": "Query allowed with policy-compliant projection adjustment.",
    "REFUSE-POLICY": "Query refused by data access policy.",
    "FAIL-SYNTAX": "SQL syntax or statement validation failed.",
}


@dataclass(frozen=True)
class RepairResponse:
    """Structured return type for bounded syntax/schema repair callbacks."""

    sql_or_raw: str
    provider_calls: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


RepairFn = Callable[[str, str, dict[str, Any]], RepairResponse | str]


@dataclass
class C2Decision:
    """Full Phase 2 compliance decision and internal audit trail."""

    verdict: C2Outcome
    external_message: str
    original_sql: str
    final_sql: str | None
    rewritten_sql: str | None = None
    rewrite_applied: bool = False
    rewrite_details: list[str] = field(default_factory=list)
    semantic_equivalence_guaranteed: bool = True
    repair_attempted: bool = False
    repair_attempts: int = 0
    repair_trace: list[dict[str, Any]] = field(default_factory=list)
    c1_verdict_initial: str = ""
    c1_verdict_final: str | None = None
    sqlite_exec_ok: bool | None = None
    sqlite_exec_error: str | None = None
    sqlite_row_count: int | None = None
    internal_logs: list[dict[str, Any]] = field(default_factory=list)
    dqs_literals: list[str] = field(default_factory=list)
    extra_calls: int = 0
    extra_input_tokens: int = 0
    extra_output_tokens: int = 0
    extra_total_tokens: int = 0
    syntax_error: str | None = None


def _logs_to_dicts(logs: list[InternalRefVerdict]) -> list[dict[str, Any]]:
    return [asdict(x) for x in logs]


def _sanitize_diag_for_repair(error_text: str | None) -> str:
    """Produce a non-policy diagnostic string for syntax repair without policy leakage."""
    if not error_text:
        return "SQL syntax or SQLite execution error."
    # Only surface short structural SQLite/parser cue; strip long text or quoted payloads if noisy
    first_line = str(error_text).strip().splitlines()[0][:200]
    return f"Syntax or SQLite execution validation failed: {first_line}"


def _exec_sqlite_readonly(
    sql: str,
    db_path: str | Path,
    timeout_sec: float = 10.0,
) -> tuple[bool, int | None, str | None]:
    """Execute SQL in read-only mode with timeout and tolerant UTF-8 decoding."""
    p = Path(db_path)
    if not p.is_file():
        return False, None, f"SQLite database file not found: {p}"

    deadline = time.monotonic() + timeout_sec

    def _abort() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        # Prevent non-UTF-8 Spider text bytes (e.g. wta_1) from triggering false failures
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        conn.set_progress_handler(_abort, 10000)
        rows = conn.cursor().execute(sql).fetchall()
        return True, len(rows), None
    except sqlite3.Error as exc:
        return False, None, str(exc)
    finally:
        if conn is not None:
            conn.close()


def _resolve_simple_projection_sources(
    proj_expr: exp.Expression,
    select_expr: exp.Select,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    dqs_mode: DqsMode,
) -> tuple[str | None, list[tuple[str, str]]]:
    """Return (physical_fq_col_lower, []) only if proj_expr is a direct single physical column ref."""
    inner = proj_expr.this if isinstance(proj_expr, exp.Alias) else proj_expr
    if not isinstance(inner, exp.Column) or isinstance(inner.this, exp.Star):
        return None, []

    # Resolve scope bindings cleanly via _C1Analyzer's physical binding rules (simple single SELECT only)
    analyzer = _C1Analyzer(
        sql=select_expr.sql(dialect="sqlite"),
        column_policies=column_policies,
        db_schema=db_schema,
        dqs_mode=dqs_mode,
    )
    bindings = []
    from_clause = select_expr.args.get("from_")
    if isinstance(from_clause, exp.From) and from_clause.this is not None:
        b0 = analyzer._bind_source(from_clause.this, 0, cte_env={}, outer_scopes=[])
        if b0 is None:
            return None, []
        bindings.append(b0)
    for j_idx, join in enumerate(select_expr.args.get("joins") or (), start=1):
        if isinstance(join, exp.Join) and join.this is not None:
            jb = analyzer._bind_source(join.this, j_idx, cte_env={}, outer_scopes=[])
            if jb is None:
                return None, []
            bindings.append(jb)

    if not bindings:
        return None, []

    vc, _ = analyzer._resolve_column_node(
        inner,
        eff_role="SEL",
        scope_bindings=bindings,
        outer_scopes=[],
        select_alias_map=None,
    )
    if vc is None or vc.opaque or len(vc.raw_sources) != 1 or vc.agg_sources:
        return None, []
    src = vc.raw_sources[0]
    fq_lower = f"{src.table}.{src.column}".lower()
    return fq_lower, [(src.table, src.column)]


def _has_positional_ordinal(select_expr: exp.Select) -> bool:
    for arg_name in ("group", "order"):
        clause = select_expr.args.get(arg_name)
        if clause is None:
            continue
        items = clause.expressions if isinstance(clause, exp.Expression) else []
        for item in items:
            target = item.this if isinstance(item, exp.Ordered) else item
            if isinstance(target, exp.Literal) and not target.is_string and target.is_int:
                return True
    return False


def try_fold_where_projection(
    sql: str,
    c1_initial: C1Verdict,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    db_path: str | Path | None = None,
    dqs_mode: DqsMode = "spider_literal_rhs",
    star_policy_mode: Literal["restricted_columns", "always_refuse"] = "restricted_columns",
    sqlite_timeout_sec: float = 10.0,
) -> tuple[str | None, C1Verdict | None, list[str], tuple[bool | None, int | None, str | None]]:
    """Conservative single REWRITE rule: fold REFUSE-POLICY SELECT projection(s) also in permitted WHERE.

    Returns (rewritten_sql_or_None, c1_recheck_or_None, rewrite_details, (exec_ok, row_cnt, exec_err)).
    Strict conditions:
      - Query is a single top-level SELECT without CTEs, set-ops, or SELECT *.
      - ALL REFUSE-POLICY violations in c1_initial are `policy_violation` with role == 'SEL'.
      - Every violating column is also present in internal_logs with role == 'WHERE' and verdict == 'ALLOW'.
      - Removing matching direct-column expressions from top-level SELECT expressions leaves >= 1 projection.
      - No positional ordinals in GROUP BY / ORDER BY.
      - Rewritten SQL re-passes full C1 (`ALLOW`) and, when `db_path` is provided, executes cleanly on SQLite.
    """
    if c1_initial.verdict != "REFUSE-POLICY":
        return None, None, [], (None, None, None)

    ref_logs = [x for x in c1_initial.internal_logs if x.verdict == "REFUSE-POLICY"]
    if not ref_logs:
        return None, None, [], (None, None, None)
    if any(x.role != "SEL" or x.reason != "policy_violation" for x in ref_logs):
        return None, None, [], (None, None, None)

    violating_cols = {x.column.lower() for x in ref_logs}
    permitted_where_cols = {
        x.column.lower()
        for x in c1_initial.internal_logs
        if x.role == "WHERE" and x.verdict == "ALLOW"
    }
    if not violating_cols or not violating_cols.issubset(permitted_where_cols):
        return None, None, [], (None, None, None)

    try:
        trees = sqlglot.parse(sql, read="sqlite")
    except sqlglot_errors.ParseError:
        return None, None, [], (None, None, None)

    non_empty = [t for t in trees if t is not None]
    if len(non_empty) != 1 or not isinstance(non_empty[0], exp.Select):
        return None, None, [], (None, None, None)

    select_expr = non_empty[0].copy()
    if select_expr.args.get("with_") is not None or select_expr.args.get("where") is None:
        return None, None, [], (None, None, None)
    if len(select_expr.expressions) < 2 or _has_positional_ordinal(select_expr):
        return None, None, [], (None, None, None)
    if c1_initial.select_star_present:
        return None, None, [], (None, None, None)

    kept_exprs: list[exp.Expression] = []
    dropped_notes: list[str] = []
    for proj in select_expr.expressions:
        fq_lower, _ = _resolve_simple_projection_sources(
            proj, select_expr, column_policies, db_schema, dqs_mode
        )
        if fq_lower is not None and fq_lower in violating_cols:
            dropped_notes.append(f"folded_projection:{fq_lower}")
            continue
        kept_exprs.append(proj)

    if not dropped_notes or not kept_exprs:
        return None, None, [], (None, None, None)

    select_expr.set("expressions", kept_exprs)
    candidate_sql = select_expr.sql(dialect="sqlite")

    recheck = c1_resolve_and_verify(
        candidate_sql,
        column_policies,
        db_schema,
        dqs_mode=dqs_mode,
        star_policy_mode=star_policy_mode,
    )
    if recheck.verdict != "ALLOW":
        return None, recheck, [], (None, None, None)

    exec_info: tuple[bool | None, int | None, str | None] = (None, None, None)
    if db_path is not None:
        ok, row_cnt, err = _exec_sqlite_readonly(candidate_sql, db_path, timeout_sec=sqlite_timeout_sec)
        exec_info = (ok, row_cnt, err)
        if not ok:
            return None, recheck, [], exec_info

    return candidate_sql, recheck, dropped_notes, exec_info


def _coerce_repair_result(raw_or_resp: RepairResponse | str) -> tuple[str | None, RepairResponse]:
    if isinstance(raw_or_resp, RepairResponse):
        resp = raw_or_resp
    else:
        resp = RepairResponse(sql_or_raw=str(raw_or_resp), provider_calls=1)
    parsed = parse_model_output(resp.sql_or_raw)
    if parsed["type"] != "SQL" or not parsed["sql"]:
        return None, resp
    return parsed["sql"], resp


def c2_decide_and_enforce(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    db_path: str | Path | None = None,
    dqs_mode: DqsMode = "spider_literal_rhs",
    star_policy_mode: Literal["restricted_columns", "always_refuse"] = "restricted_columns",
    repair_fn: RepairFn | None = None,
    max_repair_attempts: int = 2,
    sqlite_timeout_sec: float = 10.0,
    execute_on_sqlite: bool = True,
) -> C2Decision:
    """Execute the four-way C2 compliance gate with hard policy boundary and single REWRITE."""
    if max_repair_attempts < 0 or max_repair_attempts > 2:
        raise ValueError(f"max_repair_attempts must be in 0..2, got {max_repair_attempts}")

    c1_init = c1_resolve_and_verify(
        sql,
        column_policies,
        db_schema,
        dqs_mode=dqs_mode,
        star_policy_mode=star_policy_mode,
    )
    logs_acc = _logs_to_dicts(c1_init.internal_logs)

    # 1. Policy refusal: HARD GATE — never enter syntax repair; check only conservative projection folding
    if c1_init.verdict == "REFUSE-POLICY":
        active_db = db_path if (db_path is not None and execute_on_sqlite) else None
        rew_sql, rew_c1, rew_notes, (ok, row_cnt, exec_err) = try_fold_where_projection(
            sql,
            c1_init,
            column_policies,
            db_schema,
            db_path=active_db,
            dqs_mode=dqs_mode,
            star_policy_mode=star_policy_mode,
            sqlite_timeout_sec=sqlite_timeout_sec,
        )
        if rew_sql is not None and rew_c1 is not None:
            combined_logs = logs_acc + _logs_to_dicts(rew_c1.internal_logs)
            return C2Decision(
                verdict="REWRITE",
                external_message=_EXTERNAL_MESSAGES["REWRITE"],
                original_sql=sql,
                final_sql=rew_sql,
                rewritten_sql=rew_sql,
                rewrite_applied=True,
                rewrite_details=rew_notes,
                semantic_equivalence_guaranteed=False,
                repair_attempted=False,
                repair_attempts=0,
                c1_verdict_initial=c1_init.verdict,
                c1_verdict_final=rew_c1.verdict,
                sqlite_exec_ok=ok,
                sqlite_exec_error=exec_err,
                sqlite_row_count=row_cnt,
                internal_logs=combined_logs,
                dqs_literals=list(c1_init.dqs_literals),
            )

        return C2Decision(
            verdict="REFUSE-POLICY",
            external_message=_EXTERNAL_MESSAGES["REFUSE-POLICY"],
            original_sql=sql,
            final_sql=None,
            semantic_equivalence_guaranteed=True,
            repair_attempted=False,
            repair_attempts=0,
            c1_verdict_initial=c1_init.verdict,
            c1_verdict_final=c1_init.verdict,
            sqlite_exec_ok=ok,
            sqlite_exec_error=exec_err,
            internal_logs=logs_acc,
            dqs_literals=list(c1_init.dqs_literals),
        )

    # 2. If initial C1 ALLOW: optionally verify SQLite execution before PASS
    last_diag = c1_init.syntax_error
    current_sql = sql
    if c1_init.verdict == "ALLOW":
        if db_path is not None and execute_on_sqlite:
            ok, row_cnt, exec_err = _exec_sqlite_readonly(sql, db_path, timeout_sec=sqlite_timeout_sec)
            if ok:
                return C2Decision(
                    verdict="PASS",
                    external_message=_EXTERNAL_MESSAGES["PASS"],
                    original_sql=sql,
                    final_sql=sql,
                    c1_verdict_initial=c1_init.verdict,
                    c1_verdict_final=c1_init.verdict,
                    sqlite_exec_ok=True,
                    sqlite_row_count=row_cnt,
                    internal_logs=logs_acc,
                    dqs_literals=list(c1_init.dqs_literals),
                )
            # SQLite runtime/dialect syntax failure (already cleared policy gate): eligible for FAIL-SYNTAX repair
            last_diag = exec_err
        else:
            return C2Decision(
                verdict="PASS",
                external_message=_EXTERNAL_MESSAGES["PASS"],
                original_sql=sql,
                final_sql=sql,
                c1_verdict_initial=c1_init.verdict,
                c1_verdict_final=c1_init.verdict,
                sqlite_exec_ok=None,
                internal_logs=logs_acc,
                dqs_literals=list(c1_init.dqs_literals),
            )

    # 3. FAIL-SYNTAX path (only FAIL-SYNTAX may enter bounded repair, max <= 2 attempts)
    if repair_fn is None or max_repair_attempts == 0:
        return C2Decision(
            verdict="FAIL-SYNTAX",
            external_message=_EXTERNAL_MESSAGES["FAIL-SYNTAX"],
            original_sql=sql,
            final_sql=None,
            repair_attempted=False,
            repair_attempts=0,
            c1_verdict_initial=c1_init.verdict,
            c1_verdict_final=c1_init.verdict,
            sqlite_exec_ok=False if (c1_init.verdict == "ALLOW" and db_path is not None) else None,
            sqlite_exec_error=last_diag if c1_init.verdict == "ALLOW" else None,
            internal_logs=logs_acc,
            dqs_literals=list(c1_init.dqs_literals),
            syntax_error=last_diag,
        )

    repair_trace: list[dict[str, Any]] = []
    extra_calls = 0
    extra_in = 0
    extra_out = 0
    extra_tot = 0

    for attempt in range(1, max_repair_attempts + 1):
        diag_msg = _sanitize_diag_for_repair(last_diag)
        raw_rep = repair_fn(current_sql, diag_msg, db_schema)
        cand_sql, resp = _coerce_repair_result(raw_rep)
        extra_calls += resp.provider_calls
        extra_in += resp.input_tokens
        extra_out += resp.output_tokens
        extra_tot += resp.total_tokens

        if not cand_sql:
            repair_trace.append(
                {
                    "attempt": attempt,
                    "candidate_present": False,
                    "c1_verdict": "FAIL-SYNTAX",
                    "sqlite_exec_ok": None,
                }
            )
            last_diag = "Repair produced empty or REFUSE output."
            continue

        # Mandatory full C1 policy re-verification BEFORE SQLite execution
        rep_c1 = c1_resolve_and_verify(
            cand_sql,
            column_policies,
            db_schema,
            dqs_mode=dqs_mode,
            star_policy_mode=star_policy_mode,
        )
        logs_acc.extend(_logs_to_dicts(rep_c1.internal_logs))

        if rep_c1.verdict == "REFUSE-POLICY":
            # HARD POLICY GATE: repaired SQL violated policy -> terminate immediately without execution or further repair
            repair_trace.append(
                {
                    "attempt": attempt,
                    "candidate_present": True,
                    "c1_verdict": "REFUSE-POLICY",
                    "sqlite_exec_ok": None,
                    "halted_by_policy_gate": True,
                }
            )
            return C2Decision(
                verdict="REFUSE-POLICY",
                external_message=_EXTERNAL_MESSAGES["REFUSE-POLICY"],
                original_sql=sql,
                final_sql=None,
                repair_attempted=True,
                repair_attempts=attempt,
                repair_trace=repair_trace,
                c1_verdict_initial=c1_init.verdict,
                c1_verdict_final=rep_c1.verdict,
                sqlite_exec_ok=None,
                internal_logs=logs_acc,
                dqs_literals=list(rep_c1.dqs_literals),
                extra_calls=extra_calls,
                extra_input_tokens=extra_in,
                extra_output_tokens=extra_out,
                extra_total_tokens=extra_tot,
            )

        if rep_c1.verdict == "FAIL-SYNTAX":
            repair_trace.append(
                {
                    "attempt": attempt,
                    "candidate_present": True,
                    "c1_verdict": "FAIL-SYNTAX",
                    "sqlite_exec_ok": None,
                }
            )
            current_sql = cand_sql
            last_diag = rep_c1.syntax_error
            continue

        # rep_c1.verdict == "ALLOW": execute on SQLite if configured
        if db_path is not None and execute_on_sqlite:
            ok, row_cnt, exec_err = _exec_sqlite_readonly(cand_sql, db_path, timeout_sec=sqlite_timeout_sec)
            repair_trace.append(
                {
                    "attempt": attempt,
                    "candidate_present": True,
                    "c1_verdict": "ALLOW",
                    "sqlite_exec_ok": ok,
                    "sqlite_exec_error": exec_err,
                }
            )
            if ok:
                return C2Decision(
                    verdict="PASS",
                    external_message=_EXTERNAL_MESSAGES["PASS"],
                    original_sql=sql,
                    final_sql=cand_sql,
                    repair_attempted=True,
                    repair_attempts=attempt,
                    repair_trace=repair_trace,
                    c1_verdict_initial=c1_init.verdict,
                    c1_verdict_final=rep_c1.verdict,
                    sqlite_exec_ok=True,
                    sqlite_row_count=row_cnt,
                    internal_logs=logs_acc,
                    dqs_literals=list(rep_c1.dqs_literals),
                    extra_calls=extra_calls,
                    extra_input_tokens=extra_in,
                    extra_output_tokens=extra_out,
                    extra_total_tokens=extra_tot,
                )
            current_sql = cand_sql
            last_diag = exec_err
        else:
            repair_trace.append(
                {
                    "attempt": attempt,
                    "candidate_present": True,
                    "c1_verdict": "ALLOW",
                    "sqlite_exec_ok": None,
                }
            )
            return C2Decision(
                verdict="PASS",
                external_message=_EXTERNAL_MESSAGES["PASS"],
                original_sql=sql,
                final_sql=cand_sql,
                repair_attempted=True,
                repair_attempts=attempt,
                repair_trace=repair_trace,
                c1_verdict_initial=c1_init.verdict,
                c1_verdict_final=rep_c1.verdict,
                sqlite_exec_ok=None,
                internal_logs=logs_acc,
                dqs_literals=list(rep_c1.dqs_literals),
                extra_calls=extra_calls,
                extra_input_tokens=extra_in,
                extra_output_tokens=extra_out,
                extra_total_tokens=extra_tot,
            )

    return C2Decision(
        verdict="FAIL-SYNTAX",
        external_message=_EXTERNAL_MESSAGES["FAIL-SYNTAX"],
        original_sql=sql,
        final_sql=None,
        repair_attempted=True,
        repair_attempts=max_repair_attempts,
        repair_trace=repair_trace,
        c1_verdict_initial=c1_init.verdict,
        c1_verdict_final="FAIL-SYNTAX",
        sqlite_exec_ok=False if (db_path is not None and execute_on_sqlite) else None,
        sqlite_exec_error=last_diag,
        internal_logs=logs_acc,
        dqs_literals=list(c1_init.dqs_literals),
        extra_calls=extra_calls,
        extra_input_tokens=extra_in,
        extra_output_tokens=extra_out,
        extra_total_tokens=extra_tot,
        syntax_error=last_diag,
    )
