"""Run sqloxide independent column-role oracle across 532 (7B) and 521 (14B) executed Arm 4 queries."""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ARTIFACT_ROOT / "outputs" / "a2_sqloxide"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sqloxide_role_extractor import audit_sql_with_sqloxide, run_unit_tests  # noqa: E402


def ub95_zero(n: int) -> float:
    return round((1.0 - (0.05 ** (1.0 / n))) * 100.0, 2) if n > 0 else 0.0


def load_schemas_raw(tables_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(tables_path.read_text(encoding="utf-8"))
    return {db["db_id"]: db for db in data}


def is_complex_query(sql: str) -> bool:
    u = sql.upper()
    return any(k in u for k in ("WITH ", "JOIN ", "GROUP BY", "ORDER BY", "OVER (", "OVER(", "(SELECT "))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unit_res = run_unit_tests()
    schemas = load_schemas_raw(ARTIFACT_ROOT / "external" / "spider_data" / "spider_data" / "tables.json")
    dev_list = json.loads((ARTIFACT_ROOT / "upstream_pcc_sql" / "data" / "dev.json").read_text(encoding="utf-8"))
    dev_by_id = {str(r["id"]): r for r in dev_list}

    summary: dict[str, Any] = {"unit_tests": unit_res, "models": {}}
    queue_rows: list[dict[str, Any]] = []
    agree_complex_pool: list[dict[str, Any]] = []

    for model_tag in ("qwen7b", "qwen14b"):
        c2_path = ARTIFACT_ROOT / "outputs" / f"scored_{model_tag}" / "scored_c2_compat.jsonl"
        c2_rows = [json.loads(l) for l in c2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        exec_rows = [r for r in c2_rows if r["arm_verdict"] == "PASS"]

        # Verify overlay execution parity
        for ov in ("tier_a_rowid_hash", "tier_b_fk_coherent"):
            ov_items = [
                json.loads(l)
                for l in (ARTIFACT_ROOT / "outputs" / "four_arms_both_overlays" / f"{ov}_{model_tag}_arm4_sequreql_full_items.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if l.strip()
            ]
            ov_pass = sum(1 for x in ov_items if x["verdict"] == "PASS")
            assert ov_pass == len(exec_rows), f"{model_tag} {ov}: {ov_pass} != {len(exec_rows)}"

        vc = Counter()
        fallback_n = 0
        per_item = []

        for r in exec_rows:
            qid = r["id"]
            db_id = r["db_id"]
            sql = r["final_sql"] or r["candidate_sql"] or ""
            pols = dev_by_id[qid]["column_policies"]
            res = audit_sql_with_sqloxide(sql, pols, schemas[db_id])
            vc[res.verdict] += 1
            if res.fallback_used:
                fallback_n += 1

            row_rec = {
                "model": model_tag,
                "id": qid,
                "db_id": db_id,
                "gold_label_type": r["gold_label_type"],
                "sequreql_verdict": r["arm_verdict"],
                "sqloxide_verdict": res.verdict,
                "dialect_used": res.dialect_used,
                "fallback_used": res.fallback_used,
                "sqloxide_violations": json.dumps(res.violations),
                "sqloxide_unresolved": json.dumps(res.unresolved),
                "sqloxide_parser_error": res.parser_error or "",
                "sql": sql,
                "human_label": "",
            }
            per_item.append(row_rec)

            if res.verdict != "PASS":
                queue_rows.append({**row_rec, "queue_reason": f"sqloxide_{res.verdict}"})
            elif is_complex_query(sql):
                agree_complex_pool.append({**row_rec, "queue_reason": "agree_complex_sample_50"})

        n_exec = len(exec_rows)
        n_disagree = vc["REFUSE-POLICY"]
        n_err = vc["PARSER_ERROR"]
        n_unres = vc["UNRESOLVED"]
        n_pass = vc["PASS"]
        summary["models"][model_tag] = {
            "n_executed_arm4": n_exec,
            "verdict_counts": dict(vc),
            "agree_pass": n_pass,
            "disagree_refuse_policy": n_disagree,
            "disagree_ub95_pct": ub95_zero(n_exec) if n_disagree == 0 else None,
            "parser_error": n_err,
            "parser_error_ub95_pct": ub95_zero(n_exec) if n_err == 0 else None,
            "unresolved": n_unres,
            "unresolved_ub95_pct": ub95_zero(n_exec) if n_unres == 0 else None,
            "generic_fallback_count": fallback_n,
        }
        (OUT_DIR / f"sqloxide_audit_{model_tag}.jsonl").write_text(
            "\n".join(json.dumps(x) for x in per_item) + "\n", encoding="utf-8"
        )

    rng = random.Random(20261218)
    sampled_50 = rng.sample(agree_complex_pool, min(50, len(agree_complex_pool)))
    all_queue = queue_rows + sampled_50

    fieldnames = [
        "queue_reason",
        "model",
        "id",
        "db_id",
        "gold_label_type",
        "sequreql_verdict",
        "sqloxide_verdict",
        "dialect_used",
        "fallback_used",
        "sqloxide_violations",
        "sqloxide_unresolved",
        "sqloxide_parser_error",
        "sql",
        "human_label",
    ]
    with (OUT_DIR / "adjudication_queue.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in all_queue:
            w.writerow(row)

    summary["adjudication_queue"] = {
        "total_rows": len(all_queue),
        "disagreements_and_errors": len(queue_rows),
        "agree_complex_pool_size": len(agree_complex_pool),
        "agree_complex_sampled": len(sampled_50),
        "seed": 20261218,
    }
    (OUT_DIR / "a2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
