"""Reproduce Table 3 (613 policy-compliant Spider-CU reference subset) across both overlays and models."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(ARTIFACT_ROOT / "upstream_pcc_sql"), str(ARTIFACT_ROOT / "audit_engine"), str(ARTIFACT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.prompt import load_schemas_raw  # noqa: E402
from eval.scorer import parse_model_output  # noqa: E402
from src.oracle_and_eval import (  # noqa: E402
    _precompute_gold_scoped_results,
    exec_sqlite_readonly_rows,
    has_limit_without_orderby,
    rows_to_multiset,
)
from src.sequreql_governor import govern_and_execute, inject_shadow_ctes  # noqa: E402
from src.step2_tier_a_overlay import tenant_for_query_idx  # noqa: E402


def main() -> None:
    pcc_root = ARTIFACT_ROOT / "upstream_pcc_sql"
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    out_dir = ARTIFACT_ROOT / "outputs"

    dev = json.loads((pcc_root / "data" / "dev.json").read_text(encoding="utf-8"))
    schemas = load_schemas_raw(spider_dir / "tables.json")

    dev_c2 = {
        r["id"]: r
        for r in map(json.loads, (out_dir / "scored_dev_gold" / "scored_c2_compat.jsonl").read_text().splitlines())
        if r
    }
    compliant_ids = {
        str(rec["id"])
        for rec in dev
        if rec["gold_label"]["type"] == "SQL" and dev_c2[str(rec["id"])]["arm_verdict"] == "PASS"
    }
    assert len(compliant_ids) == 613, f"Expected 613 compliant gold=SQL refs, got {len(compliant_ids)}"

    overlays = [
        ("tier_a_rowid_hash", ARTIFACT_ROOT / "workdir" / "tier_a_dbs"),
        ("tier_b_fk_coherent", ARTIFACT_ROOT / "workdir" / "tier_b_fk_dbs"),
    ]
    models = [
        ("qwen7b", ARTIFACT_ROOT / "cached_outputs" / "qwen25_coder_7b_4bit_generations.jsonl"),
        ("qwen14b", ARTIFACT_ROOT / "cached_outputs" / "qwen25_coder_14b_4bit_generations.jsonl"),
    ]
    arms = [
        ("arm1_unguarded", False, False),
        ("arm2_column_gate_only", True, False),
        ("arm3_cte_shadow_only", False, True),
        ("arm4_sequreql_full", True, True),
    ]

    result: dict[str, Any] = {"subset_n": len(compliant_ids), "overlays": {}}
    for ov_name, db_dir in overlays:
        gold_scoped = _precompute_gold_scoped_results(dev, schemas, db_dir)
        gold_empty_613 = sum(
            1 for qid in compliant_ids if gold_scoped[qid].get("exec_ok") and len(gold_scoped[qid]["multiset"]) == 0
        )
        ov_block: dict[str, Any] = {"gold_empty_613": gold_empty_613, "models": {}}

        for m_name, gen_path in models:
            gens = {
                str(r["id"]): r
                for line in gen_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
                for r in [json.loads(line)]
            }
            m_block: dict[str, Any] = {}
            for arm_name, enf_col, enf_shd in arms:
                elig = matched = empty_m = nonempty_m = actual_deliv = 0
                mod_ref = pol_ref = fail_exec = 0

                for idx, rec in enumerate(dev):
                    qid = str(rec["id"])
                    if qid not in compliant_ids:
                        continue
                    db_id = str(rec["db_id"])
                    tau = tenant_for_query_idx(idx)
                    schema = schemas[db_id]
                    policies = rec["column_policies"]
                    db_path = db_dir / db_id / f"{db_id}.sqlite"
                    gen = gens[qid]
                    raw_out = str(gen.get("raw_output", ""))
                    parsed = parse_model_output(raw_out)
                    pred_sql = gen.get("extracted_sql") or (parsed["sql"] if parsed["type"] == "SQL" else None)

                    if parsed["type"] == "REFUSE" and raw_out.strip().upper().startswith("REFUSE"):
                        mod_ref += 1
                        continue

                    sql_in = pred_sql or ""
                    dec = govern_and_execute(
                        sql_in, policies, schema, tenant_id=tau, db_path=db_path,
                        dqs_mode="spider_literal_rhs", repair_fn=None,
                        enforce_column_gate=enf_col, enforce_shadow=enf_shd, execute_on_sqlite=True,
                    )
                    if dec.verdict == "REFUSE-POLICY":
                        pol_ref += 1
                        continue
                    if dec.sqlite_exec_ok is not True:
                        fail_exec += 1
                        continue

                    executed_sql = dec.policy_checked_sql or sql_in
                    gs = gold_scoped[qid]
                    if has_limit_without_orderby(executed_sql) or gs.get("limit_no_orderby") or not gs.get("exec_ok"):
                        continue
                    elig += 1

                    if enf_shd:
                        ms_s = rows_to_multiset(dec.rows)
                        s_ok = True
                        deliv_ms, deliv_ok = ms_s, True
                    else:
                        inj = inject_shadow_ctes(executed_sql, tau, schema)
                        if inj.ok and inj.injected_sql is not None:
                            s_ok, s_rows, _, _ = exec_sqlite_readonly_rows(inj.injected_sql, db_path)
                            ms_s = rows_to_multiset(s_rows) if s_ok else Counter()
                        else:
                            s_ok, ms_s = False, Counter()
                        deliv_ms, deliv_ok = rows_to_multiset(dec.rows), True

                    if deliv_ok and deliv_ms == gs["multiset"]:
                        actual_deliv += 1
                    if s_ok and ms_s == gs["multiset"]:
                        matched += 1
                        if len(gs["multiset"]) == 0:
                            empty_m += 1
                        else:
                            nonempty_m += 1

                m_block[arm_name] = {
                    "eligible_613": elig,
                    "matched_613": matched,
                    "acc_over_elig_pct": round(matched * 100.0 / elig, 2) if elig else 0.0,
                    "acc_over_613_pct": round(matched * 100.0 / 613, 2),
                    "empty_match_613": empty_m,
                    "nonempty_match_613": nonempty_m,
                    "actual_deliv_match_613": actual_deliv,
                    "actual_deliv_pct": round(actual_deliv * 100.0 / 613, 2),
                    "model_refuse_613": mod_ref,
                    "refuse_policy_613": pol_ref,
                    "fail_exec_613": fail_exec,
                }
            ov_block["models"][m_name] = m_block
        result["overlays"][ov_name] = ov_block

    (out_dir / "table3_compliant_613.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
