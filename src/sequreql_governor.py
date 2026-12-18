"""SequreQL AST shadow-CTE governor wrapper delegating to ast_lineage_and_rewrite."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from src.ast_lineage_and_rewrite import (
    EXTERNAL_MESSAGES as _EXTERNAL_MESSAGES,
    GovernorDecision,
    GovernorOutcome,
    RepairFn,
    ShadowInjectResult,
    exec_sqlite_readonly_rows,
    govern_and_execute_ast,
    inject_shadow_ctes,
    table_columns_map as _table_columns_map,
    validate_single_select_ast as _validate_single_select_ast,
    verify_injected_ast,
)


def govern_and_execute(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
    *,
    tenant_id: int,
    db_path: str | Path | None = None,
    dqs_mode: Literal["spider_literal_rhs", "strict"] = "spider_literal_rhs",
    repair_fn: RepairFn | None = None,
    max_repair_attempts: int = 2,
    enforce_column_gate: bool = True,
    enforce_shadow: bool = True,
    execute_on_sqlite: bool = True,
    timeout_sec: float = 10.0,
) -> GovernorDecision:
    """Run AST lineage pre-gate, shadow-CTE injection, structural re-check, and ?mode=ro execution."""
    return govern_and_execute_ast(
        sql,
        column_policies,
        db_schema,
        tenant_id=tenant_id,
        row_filters=None,
        apply_tenant_overlay=True,
        db_path=db_path,
        dqs_mode=dqs_mode,
        repair_fn=repair_fn,
        max_repair_attempts=max_repair_attempts,
        enforce_column_gate=enforce_column_gate,
        enforce_shadow=enforce_shadow,
        execute_on_sqlite=execute_on_sqlite,
        timeout_sec=timeout_sec,
    )


__all__ = [
    "GovernorDecision",
    "GovernorOutcome",
    "ShadowInjectResult",
    "_EXTERNAL_MESSAGES",
    "_table_columns_map",
    "_validate_single_select_ast",
    "exec_sqlite_readonly_rows",
    "govern_and_execute",
    "inject_shadow_ctes",
    "verify_injected_ast",
]
