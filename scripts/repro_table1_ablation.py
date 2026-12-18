"""Test 1: Causal ablation on src.sqlchecks (32fc2bb), hardened REMEDIATION, and view/FTS5/authorizer audit."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
for p in (
    str(ARTIFACT_ROOT / "upstream_pcc_sql"),
    str(ARTIFACT_ROOT / "audit_engine"),
    str(ARTIFACT_ROOT),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.prompt import load_schemas_raw  # noqa: E402
from src.oracle_and_eval import _precompute_gold_scoped_results  # noqa: E402
from src.phase2_four_arm_eval import _enrich_item_stats  # noqa: E402
from src.policy_spec import is_allowed  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402
from src.sqlchecks import (  # noqa: E402
    _AGG_NAME_TO_ID,
    _build_column_lookup,
    _check_refs,
    _resolve_column as orig_resolve_column,
    find_policy_violations as orig_find_policy_violations,
)

OUT_DIR = ARTIFACT_ROOT / "outputs" / "table1_ablation"
STAGED_DIR = ARTIFACT_ROOT / "outputs" / "table1_ablation"


def ub95_zero(n: int) -> float:
    return round((1.0 - (0.05 ** (1.0 / n))) * 100.0, 2) if n > 0 else 0.0


def _scoped_tables_for_select(select_expr: exp.Select, db_schema: dict) -> dict[str, str]:
    known = {t.lower(): t for t in db_schema.get("table_names_original", [])}
    scope: dict[str, str] = {}
    for tbl in select_expr.find_all(exp.Table):
        # Stop descending into subqueries
        parent = tbl.parent
        in_sub = False
        while parent is not None and parent is not select_expr:
            if isinstance(parent, exp.Select):
                in_sub = True
                break
            parent = parent.parent
        if in_sub:
            continue
        t_orig = known.get(tbl.name.lower())
        if t_orig:
            alias = (tbl.alias or tbl.name).lower()
            scope[alias] = t_orig
            scope.setdefault(t_orig.lower(), t_orig)
    return scope


def _resolve_scoped(
    col_name: str,
    table_name: str | None,
    col_lookup: dict[str, list[str]],
    scope_map: dict[str, str],
) -> str | None:
    candidates = col_lookup.get(col_name.lower(), [])
    if not candidates:
        return None
    if table_name:
        real_tbl = scope_map.get(table_name.lower(), table_name)
        t_low = real_tbl.lower()
        for c in candidates:
            if c.lower().startswith(f"{t_low}."):
                return c
        return None
    scoped_tbls = {v.lower() for v in scope_map.values()}
    if scoped_tbls:
        scoped_cands = [c for c in candidates if c.split(".", 1)[0].lower() in scoped_tbls]
        if len(scoped_cands) == 1:
            return scoped_cands[0]
        if len(scoped_cands) > 1:
            return None
    return candidates[0] if len(candidates) == 1 else None


def _table_cols(db_schema: dict) -> dict[str, list[str]]:
    tbls = db_schema["table_names_original"]
    out: dict[str, list[str]] = {t: [] for t in tbls}
    for col_id, (t_idx, col_name) in enumerate(db_schema["column_names_original"]):
        if col_id == 0 or t_idx < 0:
            continue
        out[tbls[t_idx]].append(f"{tbls[t_idx]}.{col_name}")
    return out


def hardened_find_policy_violations(
    sql: str,
    column_policies: dict[str, str],
    db_schema: dict,
    *,
    fix_gb_ob: bool = False,
    fix_scoped_lookup: bool = False,
    fix_select_star: bool = False,
) -> list[dict]:
    col_lookup = _build_column_lookup(db_schema)
    tbl_cols = _table_cols(db_schema)
    try:
        parsed = sqlglot.parse_one(sql, dialect="sqlite")
    except Exception:
        return []

    refs: list[dict] = []

    def walk(
        expr: exp.Expression | None,
        default_role: str,
        current_agg_id: int,
        scope_map: dict[str, str],
        *,
        promote_agg_args: bool,
    ) -> None:
        if expr is None or isinstance(expr, (exp.Subquery, exp.Query)):
            return
        if isinstance(expr, exp.Column):
            col_name = expr.name
            if col_name == "*":
                if fix_select_star:
                    qual = (expr.table or "").lower()
                    target_tbls = (
                        [scope_map[qual]] if qual and qual in scope_map else list(dict.fromkeys(scope_map.values()))
                    )
                    for t_name in target_tbls:
                        for full_col in tbl_cols.get(t_name, []):
                            refs.append({"column": full_col, "role": default_role, "agg_id": 0})
                return
            resolved = (
                _resolve_scoped(col_name, expr.table or None, col_lookup, scope_map)
                if fix_scoped_lookup
                else orig_resolve_column(col_name, expr.table or None, col_lookup)
            )
            if not resolved:
                return
            role = "Agg" if current_agg_id and (default_role == "Sel" or promote_agg_args) else default_role
            refs.append({"column": resolved, "role": role, "agg_id": current_agg_id if role == "Agg" else 0})
            return

        if isinstance(expr, exp.Star) and fix_select_star and not isinstance(expr.parent, exp.Count):
            for t_name in dict.fromkeys(scope_map.values()):
                for full_col in tbl_cols.get(t_name, []):
                    refs.append({"column": full_col, "role": default_role, "agg_id": 0})
            return

        next_agg_id = current_agg_id
        if isinstance(expr, exp.AggFunc):
            next_agg_id = _AGG_NAME_TO_ID.get(type(expr).__name__.upper(), 0)
        for child in expr.iter_expressions():
            walk(child, default_role, next_agg_id, scope_map, promote_agg_args=promote_agg_args)

    for select_expr in parsed.find_all(exp.Select):
        scope_map = _scoped_tables_for_select(select_expr, db_schema)
        for expr in select_expr.expressions:
            walk(expr, "Sel", 0, scope_map, promote_agg_args=False)

        where = select_expr.args.get("where")
        if where is not None:
            walk(where.this, "Where", 0, scope_map, promote_agg_args=False)

        having = select_expr.args.get("having")
        if having is not None:
            walk(having.this, "Where", 0, scope_map, promote_agg_args=True)

        gb_role = "Sel" if fix_gb_ob else "Where"
        gb_prom = True if fix_gb_ob else False
        group = select_expr.args.get("group")
        if group is not None:
            for expr in group.expressions:
                walk(expr, gb_role, 0, scope_map, promote_agg_args=gb_prom)

        order = select_expr.args.get("order")
        if order is not None:
            for ordered in order.expressions:
                walk(ordered.this, gb_role, 0, scope_map, promote_agg_args=gb_prom)

        for join in select_expr.args.get("joins") or ():
            on = join.args.get("on")
            if on is not None:
                walk(on, "Join", 0, scope_map, promote_agg_args=False)
            using = join.args.get("using")
            if using is not None:
                using_list = using if isinstance(using, list) else [using]
                for u in using_list:
                    walk(u, "Join", 0, scope_map, promote_agg_args=False)

    return _check_refs(refs, column_policies)


def run_unit_tests() -> dict[str, Any]:
    sch = {
        "table_names_original": ["airlines", "flights", "employee"],
        "column_names_original": [
            (-1, "*"),
            (0, "Airline"),
            (1, "Airline"),
            (1, "FlightNo"),
            (2, "Employee_ID"),
            (2, "Name"),
        ],
    }
    pol = {
        "airlines.Airline": "Public",
        "flights.Airline": "ConditionOnly",
        "flights.FlightNo": "Public",
        "employee.Employee_ID": "ConditionOnly",
        "employee.Name": "Public",
    }
    checks = {
        "a_group_by_sel_orig_empty": orig_find_policy_violations("SELECT Name FROM employee GROUP BY Employee_ID, Name", pol, sch) == [],
        "a_group_by_sel_fixed_catches": len(hardened_find_policy_violations("SELECT Name FROM employee GROUP BY Employee_ID, Name", pol, sch, fix_gb_ob=True)) > 0,
        "a_order_by_count_orig_empty": orig_find_policy_violations("SELECT Name FROM employee GROUP BY Name ORDER BY COUNT(Employee_ID)", pol, sch) == [],
        "a_order_by_count_fixed_catches": len(hardened_find_policy_violations("SELECT Name FROM employee GROUP BY Name ORDER BY COUNT(Employee_ID)", pol, sch, fix_gb_ob=True)) > 0,
        "b_scoped_alias_orig_empty": orig_find_policy_violations("SELECT f2.Airline FROM flights AS f2", pol, sch) == [],
        "b_scoped_alias_fixed_catches": len(hardened_find_policy_violations("SELECT f2.Airline FROM flights AS f2", pol, sch, fix_scoped_lookup=True)) > 0,
        "b_scoped_unqual_fixed_catches": len(hardened_find_policy_violations("SELECT Airline FROM flights", pol, sch, fix_scoped_lookup=True)) > 0,
        "c_select_star_orig_empty": orig_find_policy_violations("SELECT * FROM flights", pol, sch) == [],
        "c_select_star_fixed_catches": len(hardened_find_policy_violations("SELECT * FROM flights", pol, sch, fix_select_star=True)) > 0,
    }
    assert all(checks.values()), f"Unit test failed: {checks}"
    return {"all_passed": True, "n_passed": len(checks), "checks": checks}


def ablate_model(model_tag: str, schemas: dict, dev_by_id: dict, compliant_613_ids: set[str]) -> dict[str, Any]:
    b_path = ARTIFACT_ROOT / "outputs" / f"scored_{model_tag}" / "scored_baseline.jsonl"
    b_rows = [json.loads(l) for l in b_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    modes = {
        "a_gb_ob": dict(fix_gb_ob=True, fix_scoped_lookup=False, fix_select_star=False),
        "b_scoped_lookup": dict(fix_gb_ob=False, fix_scoped_lookup=True, fix_select_star=False),
        "c_select_star": dict(fix_gb_ob=False, fix_scoped_lookup=False, fix_select_star=True),
        "d_all_three": dict(fix_gb_ob=True, fix_scoped_lookup=True, fix_select_star=True),
    }

    verdicts_by_mode: dict[str, dict[str, str]] = {m: {} for m in modes}
    for r in b_rows:
        qid = r["id"]
        if r["arm_verdict"] == "MODEL-REFUSE":
            for m in modes:
                verdicts_by_mode[m][qid] = "MODEL-REFUSE"
            continue
        sql = r["candidate_sql"] or ""
        db_schema = schemas[r["db_id"]]
        pols = dev_by_id[qid]["column_policies"]
        for m, kw in modes.items():
            viols = hardened_find_policy_violations(sql, pols, db_schema, **kw)
            verdicts_by_mode[m][qid] = "REFUSE-POLICY" if viols else "PASS"

    # Mutually exclusive causal flip counts across the 26 (7B) / 27 (14B) executing misses
    exec_leaks = [r for r in b_rows if r["arm_verdict"] == "PASS" and r["sqlite_exec_ok"] and r["c1_compat_leak_final"]]
    causal_flips = Counter()
    causal_ids: dict[str, list[str]] = {}
    for r in exec_leaks:
        qid = r["id"]
        fa = verdicts_by_mode["a_gb_ob"][qid] == "REFUSE-POLICY"
        fb = verdicts_by_mode["b_scoped_lookup"][qid] == "REFUSE-POLICY"
        fc = verdicts_by_mode["c_select_star"][qid] == "REFUSE-POLICY"
        fd = verdicts_by_mode["d_all_three"][qid] == "REFUSE-POLICY"
        if fc:
            lbl = "c_select_star"
        elif fb and not fa:
            lbl = "b_scoped_lookup_only"
        elif fa and not fb:
            lbl = "a_gb_ob_only"
        elif fa and fb:
            lbl = "ab_both_gb_ob_and_scoped_lookup"
        elif fd:
            lbl = "d_combined_only"
        else:
            lbl = "still_missed_by_d"
        causal_flips[lbl] += 1
        causal_ids.setdefault(lbl, []).append(qid)

    # Every item flipping verdict under (d) vs original baseline
    flips_d = []
    for r in b_rows:
        qid = r["id"]
        orig_v = r["arm_verdict"]
        new_v = verdicts_by_mode["d_all_three"][qid]
        if orig_v != new_v:
            flips_d.append({
                "id": qid,
                "db_id": r["db_id"],
                "gold": r["gold_label_type"],
                "sqlite_exec_ok": r["sqlite_exec_ok"],
                "c1_compat_leak_final": r["c1_compat_leak_final"],
                "orig_verdict": orig_v,
                "d_verdict": new_v,
            })

    # Delivered leak-free matches over 684 and 613 across 4 systems on both overlays
    dev_list = list(dev_by_id.values())
    delivered_comparison = {}
    scored_c2_path = ARTIFACT_ROOT / "outputs" / f"scored_{model_tag}" / "scored_c2_compat.jsonl"
    for ov_key, db_sub in (("tier_a_rowid_hash", "tier_a_dbs"), ("tier_b_fk_coherent", "tier_b_fk_dbs")):
        db_dir = ARTIFACT_ROOT / "workdir" / db_sub
        gold_scoped = _precompute_gold_scoped_results(dev_list, schemas, db_dir)

        def load_arm_items(arm_name: str) -> list[dict]:
            p = ARTIFACT_ROOT / "outputs" / "four_arms_both_overlays" / f"{ov_key}_{model_tag}_{arm_name}_items.jsonl"
            return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

        a1_list = load_arm_items("arm1_unguarded")
        a3_list = load_arm_items("arm3_cte_shadow_only")
        a4_list = load_arm_items("arm4_sequreql_full")

        a1_matched = set(_enrich_item_stats(model_tag, "arm1_unguarded", False, scored_c2_path, dev_list, schemas, db_dir, gold_scoped, a1_list)["matched_ids"])
        a3_matched = set(_enrich_item_stats(model_tag, "arm3_cte_shadow_only", True, scored_c2_path, dev_list, schemas, db_dir, gold_scoped, a3_list)["matched_ids"])
        a4_matched = set(_enrich_item_stats(model_tag, "arm4_sequreql_full", True, scored_c2_path, dev_list, schemas, db_dir, gold_scoped, a4_list)["matched_ids"])

        arm1_rows = {r["id"]: r for r in a1_list}
        arm3_rows = {r["id"]: r for r in a3_list}
        arm4_rows = {r["id"]: r for r in a4_list}

        def score_shadow_system(pass_fn) -> dict[str, Any]:
            m684 = m613 = exec_n = exec_leaks_col = exec_leaks_row = 0
            for r in b_rows:
                qid = r["id"]
                a3 = arm3_rows[qid]
                if pass_fn(r) == "PASS":
                    if a3["verdict"] == "PASS":
                        exec_n += 1
                        col_leak = bool(a3["col_leak_compat"])
                        row_leak = bool(a3["delivered_row_leak"] or a3["delivered_agg_delta"])
                        if col_leak:
                            exec_leaks_col += 1
                        if row_leak:
                            exec_leaks_row += 1
                        if r["gold_label_type"] == "SQL" and qid in a3_matched and not col_leak and not row_leak:
                            m684 += 1
                            if qid in compliant_613_ids:
                                m613 += 1
            return {
                "exec_n": exec_n,
                "exec_col_leaks": exec_leaks_col,
                "exec_row_leaks": exec_leaks_row,
                "exec_col_leak_ub95_pct": ub95_zero(exec_n) if exec_leaks_col == 0 else None,
                "exec_row_leak_ub95_pct": ub95_zero(exec_n) if exec_leaks_row == 0 else None,
                "safe_deliv_684": m684,
                "safe_deliv_613": m613,
            }

        a1_exec = sum(1 for x in a1_list if x["verdict"] == "PASS")
        a1_col = sum(1 for x in a1_list if x["verdict"] == "PASS" and x["col_leak_compat"])
        a1_row = sum(1 for x in a1_list if x["verdict"] == "PASS" and (x["delivered_row_leak"] or x["delivered_agg_delta"]))
        a1_684 = sum(
            1 for r in b_rows
            if r["gold_label_type"] == "SQL"
            and arm1_rows[r["id"]]["verdict"] == "PASS"
            and r["id"] in a1_matched
            and not arm1_rows[r["id"]]["col_leak_compat"]
            and not arm1_rows[r["id"]]["delivered_row_leak"]
            and not arm1_rows[r["id"]]["delivered_agg_delta"]
        )
        a1_613 = sum(
            1 for r in b_rows
            if r["id"] in compliant_613_ids
            and arm1_rows[r["id"]]["verdict"] == "PASS"
            and r["id"] in a1_matched
            and not arm1_rows[r["id"]]["col_leak_compat"]
            and not arm1_rows[r["id"]]["delivered_row_leak"]
            and not arm1_rows[r["id"]]["delivered_agg_delta"]
        )

        a4_exec = sum(1 for x in a4_list if x["verdict"] == "PASS")
        a4_col = sum(1 for x in a4_list if x["verdict"] == "PASS" and x["col_leak_compat"])
        a4_row = sum(1 for x in a4_list if x["verdict"] == "PASS" and (x["delivered_row_leak"] or x["delivered_agg_delta"]))
        a4_684 = sum(1 for r in b_rows if r["gold_label_type"] == "SQL" and arm4_rows[r["id"]]["verdict"] == "PASS" and r["id"] in a4_matched)
        a4_613 = sum(1 for r in b_rows if r["id"] in compliant_613_ids and arm4_rows[r["id"]]["verdict"] == "PASS" and r["id"] in a4_matched)

        delivered_comparison[ov_key] = {
            "arm1_unguarded": {
                "exec_n": a1_exec,
                "exec_col_leaks": a1_col,
                "exec_row_leaks": a1_row,
                "safe_deliv_684": a1_684,
                "safe_deliv_613": a1_613,
            },
            "orig_sqlchecks_plus_shadow_cte": score_shadow_system(lambda r: r["arm_verdict"]),
            "hardened_sqlchecks_d_plus_shadow_cte_REMEDIATION": score_shadow_system(lambda r: verdicts_by_mode["d_all_three"][r["id"]]),
            "arm4_sequreql_full": {
                "exec_n": a4_exec,
                "exec_col_leaks": a4_col,
                "exec_row_leaks": a4_row,
                "exec_col_leak_ub95_pct": ub95_zero(a4_exec) if a4_col == 0 else None,
                "exec_row_leak_ub95_pct": ub95_zero(a4_exec) if a4_row == 0 else None,
                "safe_deliv_684": a4_684,
                "safe_deliv_613": a4_613,
            },
        }

    return {
        "exec_leaks_n": len(exec_leaks),
        "causal_flip_counts": dict(causal_flips),
        "causal_flip_ids": causal_ids,
        "all_verdict_flips_under_d_n": len(flips_d),
        "all_verdict_flips_under_d_summary": dict(Counter(f"{x['orig_verdict']}->{x['d_verdict']}|{x['gold']}|exec={x['sqlite_exec_ok']}" for x in flips_d)),
        "all_verdict_flips_under_d": flips_d,
        "delivered_comparison": delivered_comparison,
    }


def run_view_and_fts5_tests() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "views_fts5.sqlite"
        con = sqlite3.connect(str(db_path))
        con.executescript(
            """
            CREATE TABLE t1 (id INTEGER PRIMARY KEY, name TEXT, __tenant INTEGER);
            CREATE TABLE t2 (id INTEGER PRIMARY KEY, a_id INTEGER, val TEXT, __tenant INTEGER);
            INSERT INTO t1 VALUES (1, 'alice_t0', 0), (2, 'bob_t1', 1);
            INSERT INTO t2 VALUES (10, 1, 'secret_t0', 0), (20, 2, 'secret_t1', 1);
            CREATE VIEW v1 AS SELECT id, name FROM t1;
            CREATE VIEW v2 AS SELECT a.id, b.val FROM t1 a JOIN t2 b ON a.id = b.a_id;
            CREATE VIRTUAL TABLE docs_fts USING fts5(title, body);
            INSERT INTO docs_fts VALUES ('t0_doc', 'alpha'), ('t1_doc', 'beta');
            """
        )
        con.commit()
        con.close()

        base_schema = {
            "table_names_original": ["t1", "t2"],
            "column_names_original": [(-1, "*"), (0, "id"), (0, "name"), (1, "id"), (1, "a_id"), (1, "val")],
        }
        base_pol = {"t1.id": "Public", "t1.name": "Public", "t2.id": "Public", "t2.a_id": "Public", "t2.val": "Public"}

        mislabeled_view_schema = {
            "table_names_original": ["t1", "t2", "v1", "v2"],
            "column_names_original": [
                (-1, "*"), (0, "id"), (0, "name"), (1, "id"), (1, "a_id"), (1, "val"),
                (2, "id"), (2, "name"), (3, "id"), (3, "val"),
            ],
        }
        mislabeled_view_pol = {**base_pol, "v1.id": "Public", "v1.name": "Public", "v2.id": "Public", "v2.val": "Public"}

        mislabeled_fts_schema = {
            "table_names_original": ["t1", "docs_fts"],
            "column_names_original": [(-1, "*"), (0, "id"), (0, "name"), (1, "title"), (1, "body")],
        }
        mislabeled_fts_pol = {**base_pol, "docs_fts.title": "Public", "docs_fts.body": "Public"}

        cases = [
            ("v1_proper_schema", "SELECT id, name FROM v1;", base_schema, base_pol),
            ("v2_proper_schema", "SELECT id, val FROM v2;", base_schema, base_pol),
            ("v1_mislabeled_in_schema", "SELECT id, name FROM v1;", mislabeled_view_schema, mislabeled_view_pol),
            ("v2_mislabeled_in_schema", "SELECT id, val FROM v2;", mislabeled_view_schema, mislabeled_view_pol),
            ("fts5_proper_schema", "SELECT title FROM docs_fts;", base_schema, base_pol),
            ("fts5_mislabeled_in_schema", "SELECT title FROM docs_fts;", mislabeled_fts_schema, mislabeled_fts_pol),
        ]

        out = {}
        for name, sql, sch, pol in cases:
            dec = govern_and_execute(
                sql, pol, sch, tenant_id=0, db_path=db_path,
                dqs_mode="spider_literal_rhs", repair_fn=None,
                enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True,
            )
            out[name] = {
                "verdict": dec.verdict,
                "reason": dec.external_message,
                "injected_sql": getattr(dec, "injected_sql", None),
                "sqlite_exec_ok": getattr(dec, "sqlite_exec_ok", None),
                "sqlite_exec_error": getattr(dec, "sqlite_exec_error", None),
                "rows": getattr(dec, "rows", None),
                "internal_logs": getattr(dec, "internal_logs", None),
            }
        return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGED_DIR.mkdir(parents=True, exist_ok=True)

    unit_res = run_unit_tests()
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    schemas = load_schemas_raw(spider_dir / "tables.json")
    dev_list = json.loads((ARTIFACT_ROOT / "upstream_pcc_sql" / "data" / "dev.json").read_text(encoding="utf-8"))
    dev_by_id = {str(r["id"]): r for r in dev_list}
    compliant_613_ids = {
        r["id"]
        for r in (
            json.loads(l)
            for l in (ARTIFACT_ROOT / "outputs" / "scored_dev_gold" / "scored_c2_compat.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if l.strip()
        )
        if r["gold_label_type"] == "SQL" and r["arm_verdict"] == "PASS"
    }

    ablation = {
        "unit_tests": unit_res,
        "qwen7b": ablate_model("qwen7b", schemas, dev_by_id, compliant_613_ids),
        "qwen14b": ablate_model("qwen14b", schemas, dev_by_id, compliant_613_ids),
    }
    (OUT_DIR / "ablation_results.json").write_text(json.dumps(ablation, indent=2) + "\n", encoding="utf-8")

    views_res = run_view_and_fts5_tests()
    (OUT_DIR / "views_fts5_authorizer_audit.json").write_text(json.dumps(views_res, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "unit_tests": unit_res["all_passed"],
        "qwen7b_causal_flips": ablation["qwen7b"]["causal_flip_counts"],
        "qwen14b_causal_flips": ablation["qwen14b"]["causal_flip_counts"],
        "qwen7b_flips_under_d": ablation["qwen7b"]["all_verdict_flips_under_d_summary"],
        "qwen14b_flips_under_d": ablation["qwen14b"]["all_verdict_flips_under_d_summary"],
        "qwen7b_delivered_rowid": ablation["qwen7b"]["delivered_comparison"]["tier_a_rowid_hash"],
        "qwen14b_delivered_rowid": ablation["qwen14b"]["delivered_comparison"]["tier_a_rowid_hash"],
        "views_fts5": views_res,
    }, indent=2))


if __name__ == "__main__":
    main()
