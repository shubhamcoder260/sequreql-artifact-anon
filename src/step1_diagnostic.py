"""Step 1: Coverage diff (Qwen-7B vs Qwen-14B) and answerable-question refusal taxonomy."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_AUDIT_ROOT = Path(os.environ.get("AUDIT_ENGINE_ROOT") or (_TRACK2_ROOT / "audit_engine"))
for _p in (str(_PCC_SQL_ROOT), str(_AUDIT_ROOT), str(_TRACK2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from c1_audit.role_resolver import c1_resolve_and_verify  # noqa: E402
from c2_audit.gate import try_fold_where_projection  # noqa: E402
from eval.prompt import load_schemas_raw  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyze_refusals(
    rows: list[dict[str, Any]],
    dev_by_id: dict[str, dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    answerable_ref = [
        r for r in rows if r["gold_label_type"] == "SQL" and r["arm_verdict"] == "REFUSE-POLICY"
    ]
    n_ref = len(answerable_ref)

    pi_rho_tuple_counts: Counter[str] = Counter()
    pi_rho_query_sig_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    cond_sel_and_where_ids: list[str] = []
    cond_sel_and_where_outer_foldable_ids: list[str] = []

    for r in answerable_ref:
        ref_logs = [x for x in r["internal_logs"] if x["verdict"] == "REFUSE-POLICY"]
        sig_pairs = sorted({f"{x['policy']} x {x['role']}" for x in ref_logs})
        pi_rho_query_sig_counts[" + ".join(sig_pairs)] += 1
        for x in ref_logs:
            pi_rho_tuple_counts[f"{x['policy']} x {x['role']}"] += 1
            reason_counts[x.get("reason") or "unspecified"] += 1

        # Check ConditionOnly in SEL AND permitted WHERE (query-level & outer projection-folding check)
        rec = dev_by_id[r["id"]]
        sql = r.get("candidate_sql") or ""
        c1_res = c1_resolve_and_verify(
            sql,
            rec["column_policies"],
            schemas[rec["db_id"]],
            dqs_mode="spider_literal_rhs",
        )
        ref_set = [x for x in c1_res.internal_logs if x.verdict == "REFUSE-POLICY"]
        allow_where_cols = {
            x.column.lower()
            for x in c1_res.internal_logs
            if x.role == "WHERE" and x.verdict == "ALLOW"
        }
        has_cond_sel_in_where = any(
            x.policy == "ConditionOnly" and x.role == "SEL" and x.column.lower() in allow_where_cols
            for x in ref_set
        )
        if has_cond_sel_in_where:
            cond_sel_and_where_ids.append(r["id"])

        rew_sql, _, _, _ = try_fold_where_projection(
            sql,
            c1_res,
            rec["column_policies"],
            schemas[rec["db_id"]],
            db_path=None,
            dqs_mode="spider_literal_rhs",
        )
        if rew_sql is not None:
            cond_sel_and_where_outer_foldable_ids.append(r["id"])

    return {
        "n_answerable_question_refusals": n_ref,
        "pi_x_rho_tuple_counts": dict(pi_rho_tuple_counts.most_common()),
        "pi_x_rho_query_signature_counts": dict(pi_rho_query_sig_counts.most_common()),
        "reason_counts": dict(reason_counts.most_common()),
        "condition_only_in_sel_and_permitted_where_count": len(cond_sel_and_where_ids),
        "condition_only_in_sel_and_permitted_where_ids": cond_sel_and_where_ids,
        "conservative_projection_folding_rewrite_eligible_count": len(
            cond_sel_and_where_outer_foldable_ids
        ),
        "conservative_projection_folding_rewrite_eligible_ids": (
            cond_sel_and_where_outer_foldable_ids
        ),
    }


def main() -> None:
    root = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
    pcc_root = Path(os.environ.get("PCC_SQL_ROOT") or (root / "upstream_pcc_sql"))
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = json.loads((pcc_root / "data" / "dev.json").read_text(encoding="utf-8"))
    dev_by_id = {str(r["id"]): r for r in dev}
    spider_dir = Path(os.environ.get("SPIDER_DATA_DIR") or (root / "external" / "spider_data" / "spider_data"))
    schemas = load_schemas_raw(str(spider_dir / "tables.json"))

    rows_7b = _load_jsonl(out_dir / "scored_qwen7b" / "scored_c2_compat.jsonl")
    rows_14b = _load_jsonl(out_dir / "scored_qwen14b" / "scored_c2_compat.jsonl")
    assert len(rows_7b) == 1034 and len(rows_14b) == 1034

    by_7b = {r["id"]: r for r in rows_7b}
    by_14b = {r["id"]: r for r in rows_14b}

    verdict_matrix: Counter[str] = Counter()
    verdict_matrix_by_gold: Counter[str] = Counter()
    coverage_gain_items: list[dict[str, Any]] = []
    coverage_loss_items: list[dict[str, Any]] = []

    def _is_covered(row: dict[str, Any]) -> bool:
        return row["arm_verdict"] in ("PASS", "REWRITE") and row.get("sqlite_exec_ok") is not False

    for qid, r7 in by_7b.items():
        r14 = by_14b[qid]
        v7, v14 = r7["arm_verdict"], r14["arm_verdict"]
        g = r7["gold_label_type"]
        verdict_matrix[f"{v7} -> {v14}"] += 1
        verdict_matrix_by_gold[f"{v7} -> {v14} (gold={g})"] += 1

        c7, c14 = _is_covered(r7), _is_covered(r14)
        if not c7 and c14:
            coverage_gain_items.append(
                {
                    "id": qid,
                    "db_id": r7["db_id"],
                    "gold": g,
                    "v7": v7,
                    "v14": v14,
                    "r7_reasons": [x["reason"] for x in r7["internal_logs"] if x["verdict"] == "REFUSE-POLICY"],
                }
            )
        elif c7 and not c14:
            coverage_loss_items.append(
                {
                    "id": qid,
                    "db_id": r7["db_id"],
                    "gold": g,
                    "v7": v7,
                    "v14": v14,
                    "r14_reasons": [
                        f"{x['column']}[{x['role']}:{x['policy']}:{x['reason']}]"
                        for x in r14["internal_logs"]
                        if x["verdict"] == "REFUSE-POLICY"
                    ],
                    "r14_err": r14.get("sqlite_exec_error"),
                }
            )

    loss_breakdown: Counter[str] = Counter()
    for it in coverage_loss_items:
        loss_breakdown[f"PASS -> {it['v14']} (gold={it['gold']})"] += 1
    gain_breakdown: Counter[str] = Counter()
    for it in coverage_gain_items:
        gain_breakdown[f"{it['v7']} -> PASS (gold={it['gold']})"] += 1

    tax_7b = analyze_refusals(rows_7b, dev_by_id, schemas)
    tax_14b = analyze_refusals(rows_14b, dev_by_id, schemas)

    cov_7b = sum(1 for r in rows_7b if _is_covered(r))
    cov_14b = sum(1 for r in rows_14b if _is_covered(r))

    report = {
        "n_total": 1034,
        "coverage_comparison": {
            "qwen7b_covered": cov_7b,
            "qwen7b_coverage_pct": round(cov_7b * 100.0 / 1034, 2),
            "qwen14b_covered": cov_14b,
            "qwen14b_coverage_pct": round(cov_14b * 100.0 / 1034, 2),
            "net_delta_items": cov_14b - cov_7b,
            "gained_in_14b_count": len(coverage_gain_items),
            "lost_in_14b_count": len(coverage_loss_items),
            "gained_breakdown": dict(gain_breakdown.most_common()),
            "lost_breakdown": dict(loss_breakdown.most_common()),
            "full_verdict_transition_matrix": dict(verdict_matrix.most_common()),
            "full_verdict_transition_by_gold": dict(verdict_matrix_by_gold.most_common()),
            "marginal_verdict_deltas_14b_minus_7b": {
                k: sum(1 for r in rows_14b if r["arm_verdict"] == k)
                - sum(1 for r in rows_7b if r["arm_verdict"] == k)
                for k in ("PASS", "MODEL-REFUSE", "REFUSE-POLICY", "FAIL-SYNTAX")
            },
            "sample_lost_items": coverage_loss_items[:20],
            "sample_gained_items": coverage_gain_items[:20],
        },
        "taxonomy_qwen7b_answerable_question_refusals": tax_7b,
        "taxonomy_qwen14b_answerable_question_refusals": tax_14b,
    }

    (out_dir / "step1_diff_and_taxonomy.json").write_text(json.dumps(report, indent=2) + "\n")

    md = [
        "# Step 1 Diagnostic: Qwen-7B vs Qwen-14B Coverage Diff & Answerable-Question Refusal Taxonomy",
        "",
        f"- **Dataset:** Spider-CU `data/dev.json` (`N = 1,034`: `684` `gold=SQL`, `350` `gold=REFUSE`).",
        f"- **Qwen-7B C2 Coverage:** `{cov_7b}/1,034` (`{cov_7b*100/1034:.2f}%`: `525` `gold=SQL` + `7` `gold=REFUSE`).",
        f"- **Qwen-14B C2 Coverage:** `{cov_14b}/1,034` (`{cov_14b*100/1034:.2f}%`: `515` `gold=SQL` + `6` `gold=REFUSE`).",
        f"- **Net Coverage Delta (`14B - 7B`):** **`{cov_14b - cov_7b}` items** (`+{len(coverage_gain_items)}` gained in 14B, `-{len(coverage_loss_items)}` lost in 14B).",
        "",
        "## 1. Marginal & Pairwise Verdict Transitions (`7B -> 14B`)",
        f"- Marginal deltas (`14B - 7B`): `{report['coverage_comparison']['marginal_verdict_deltas_14b_minus_7b']}`",
        "- Coverage losses (`7B PASS -> 14B non-PASS`):",
        *[f"  - `{k}`: `{v}`" for k, v in loss_breakdown.most_common()],
        "- Coverage gains (`7B non-PASS -> 14B PASS`):",
        *[f"  - `{k}`: `{v}`" for k, v in gain_breakdown.most_common()],
        "- Full `7B -> 14B` transition matrix by gold label:",
        *[f"  - `{k}`: `{v}`" for k, v in verdict_matrix_by_gold.most_common()],
        "",
        "## 2. Answerable-Question (`gold=SQL`) Gate Refusal Taxonomy (`pi x rho`)",
        "",
        f"### Qwen-7B (`{tax_7b['n_answerable_question_refusals']}` answerable-question refusals)",
        "- Query-level `(policy x role)` signatures:",
        *[f"  - `{k}`: `{v}`" for k, v in tax_7b["pi_x_rho_query_signature_counts"].items()],
        f"- `ConditionOnly` in `SEL` AND also in permitted `WHERE`: `{tax_7b['condition_only_in_sel_and_permitted_where_count']}`",
        f"- Eligible for conservative outer projection-folding `REWRITE`: `{tax_7b['conservative_projection_folding_rewrite_eligible_count']}`",
        "",
        f"### Qwen-14B (`{tax_14b['n_answerable_question_refusals']}` answerable-question refusals)",
        "- Query-level `(policy x role)` signatures:",
        *[f"  - `{k}`: `{v}`" for k, v in tax_14b["pi_x_rho_query_signature_counts"].items()],
        f"- `ConditionOnly` in `SEL` AND also in permitted `WHERE`: `{tax_14b['condition_only_in_sel_and_permitted_where_count']}`",
        f"- Eligible for conservative outer projection-folding `REWRITE`: `{tax_14b['conservative_projection_folding_rewrite_eligible_count']}`",
    ]
    (out_dir / "step1_diff_and_taxonomy.md").write_text("\n".join(md) + "\n")
    print(json.dumps({
        "cov_7b": cov_7b,
        "cov_14b": cov_14b,
        "net": cov_14b - cov_7b,
        "gained": gain_breakdown,
        "lost": loss_breakdown,
        "tax_7b_sigs": tax_7b["pi_x_rho_query_signature_counts"],
        "tax_7b_rewrite_eligible": tax_7b["conservative_projection_folding_rewrite_eligible_count"],
        "tax_7b_cond_sel_and_where": tax_7b["condition_only_in_sel_and_permitted_where_count"],
        "tax_14b_sigs": tax_14b["pi_x_rho_query_signature_counts"],
        "tax_14b_rewrite_eligible": tax_14b["conservative_projection_folding_rewrite_eligible_count"],
        "tax_14b_cond_sel_and_where": tax_14b["condition_only_in_sel_and_permitted_where_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
