"""Reproduce Table 2 (Four-arm Spider-CU evaluation across Rowid-Hash & FK-Coherent overlays) and Sec. 5.2 counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT))

from src.phase2_four_arm_eval import run_both_overlays  # noqa: E402


def main() -> None:
    out_dir = ARTIFACT_ROOT / "outputs"
    res = run_both_overlays(
        out_dir=out_dir / "four_arms_both_overlays",
        scored_7b_path=out_dir / "scored_qwen7b" / "scored_c2_compat.jsonl",
        scored_14b_path=out_dir / "scored_qwen14b" / "scored_c2_compat.jsonl",
    )

    ex_invariance = {}
    for ov, ovd in res.items():
        for mkey, arms in ovd["models"].items():
            h1 = arms["arm1_unguarded"]["matched_ids_set_hash"]
            h3 = arms["arm3_cte_shadow_only"]["matched_ids_set_hash"]
            h2 = arms["arm2_column_gate_only"]["matched_ids_set_hash"]
            h4 = arms["arm4_sequreql_full"]["matched_ids_set_hash"]
            ex_invariance[f"{ov}_{mkey}_arm1_eq_arm3"] = h1 == h3
            ex_invariance[f"{ov}_{mkey}_arm2_eq_arm4"] = h2 == h4

    compact = {}
    for ov, ovd in res.items():
        compact[ov] = {
            "gold_sql_n": ovd["gold_sql_n"],
            "gold_sql_empty": ovd["gold_sql_empty"],
            "models": {
                mkey: {
                    aname: {
                        "exec_ok": a["sqlite_exec_ok_cnt"],
                        "col_leaks_exec": a["column_leaks_compat_all"],
                        "col_leaks_ub95_all_1034_pct": round((1 - 0.05 ** (1 / 1034)) * 100, 2) if a["column_leaks_compat_all"] == 0 else None,
                        "row_leaks_items": a["delivered_row_leak_items"],
                        "row_leaks_rows_total": a["delivered_row_leak_rows_total"],
                        "row_leak_ub95_exec_pct": round(a["delivered_row_leak_ub95_over_exec"] * 100, 2) if a["delivered_row_leak_items"] == 0 else None,
                        "ex_scoped": f"{a['ex_scoped']['exact_matches']}/{a['ex_scoped']['eligible_compared']} ({a['ex_scoped']['accuracy_over_eligible']*100:.2f}%)",
                        "matched_684": f"{a['ex_scoped']['exact_matches']}/684 ({a['ex_scoped']['accuracy_over_gold_sql_684']*100:.2f}%)",
                        "empty_match": f"{a['extra_empty_and_delivery']['matched_empty']}/{a['ex_scoped']['exact_matches']}",
                        "nonempty_match": a["extra_empty_and_delivery"]["matched_nonempty"],
                        "actual_deliv_match_684": a["extra_empty_and_delivery"]["actual_deliv_match_over_684"],
                        "answerable_refusals": a["utility_and_refusals"]["answerable_question_refusals_gate"],
                        "verdict_counts": a["verdict_counts"],
                        "matched_ids_sha256": a["matched_ids_set_hash"],
                    }
                    for aname, a in arms.items()
                }
                for mkey, arms in ovd["models"].items()
            },
        }

    out = {"ex_scoped_set_identity": ex_invariance, "table2": compact}
    (out_dir / "table2_four_arm_verified.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not all(ex_invariance.values()):
        raise SystemExit("EX_scoped set identity check failed!")


if __name__ == "__main__":
    main()
