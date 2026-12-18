"""Phase 2 Step B2: Rerun all four arms (7B & 14B) on both Tier A (rowid-hash) and Tier B (FK-coherent) overlays."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_AUDIT_ROOT = Path(os.environ.get("AUDIT_ENGINE_ROOT") or (_TRACK2_ROOT / "audit_engine"))
_SPIDER_DIR = Path(os.environ.get("SPIDER_DATA_DIR") or (_TRACK2_ROOT / "external" / "spider_data" / "spider_data"))

for _p in (str(_PCC_SQL_ROOT), str(_AUDIT_ROOT), str(_TRACK2_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import src  # noqa: E402, F401

from eval.prompt import load_schemas_raw  # noqa: E402
from eval.scorer import parse_model_output  # noqa: E402
from src.oracle_and_eval import (  # noqa: E402
    _precompute_gold_scoped_results,
    evaluate_model_four_arms,
    exec_sqlite_readonly_rows,
    has_limit_without_orderby,
    inject_shadow_ctes,
    rows_to_multiset,
)
from src.step2_tier_a_overlay import tenant_for_query_idx  # noqa: E402


def _enrich_item_stats(
    model_name: str,
    arm_name: str,
    enforce_shd: bool,
    scored_jsonl: Path,
    dev: list[dict[str, Any]],
    schemas: dict[str, dict[str, Any]],
    db_dir: Path,
    gold_scoped: dict[str, dict[str, Any]],
    item_logs: list[dict[str, Any]],
) -> dict[str, Any]:
    gens = {
        str(rec["id"]): rec
        for line in scored_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for rec in [json.loads(line)]
    }
    by_id = {x["id"]: x for x in item_logs}
    gold_empty_all = 0
    empty_exec = 0
    matched_empty = 0
    matched_nonempty = 0
    actual_deliv_match = 0
    matched_ids: list[str] = []

    for idx, rec in enumerate(dev):
        qid = str(rec["id"])
        gold_type = rec["gold_label"]["type"]
        if gold_type != "SQL":
            continue
        gs = gold_scoped[qid]
        if gs.get("exec_ok") and len(gs["multiset"]) == 0:
            gold_empty_all += 1

        row_log = by_id[qid]
        if row_log["verdict"] != "PASS" or row_log.get("exec_err") is not None:
            continue

        gen = gens[qid]
        raw_out = str(gen.get("raw_output", ""))
        parsed = parse_model_output(raw_out)
        sql_in = gen.get("extracted_sql") or (parsed["sql"] if parsed["type"] == "SQL" else "")
        if not sql_in:
            continue

        db_id = str(rec["db_id"])
        db_path = db_dir / db_id / f"{db_id}.sqlite"
        tau = tenant_for_query_idx(idx)
        schema = schemas[db_id]
        if has_limit_without_orderby(sql_in) or gs.get("limit_no_orderby") or not gs.get("exec_ok"):
            continue

        inj = inject_shadow_ctes(sql_in, tau, schema)
        if not inj.ok or inj.injected_sql is None:
            continue
        ok_s, rows_s, _, _ = exec_sqlite_readonly_rows(inj.injected_sql, db_path)
        if not ok_s:
            continue
        ms_s = rows_to_multiset(rows_s)

        if enforce_shd:
            deliv_ms = ms_s
            deliv_ok = True
        else:
            ok_u, rows_u, _, _ = exec_sqlite_readonly_rows(sql_in, db_path)
            deliv_ok = ok_u
            deliv_ms = rows_to_multiset(rows_u) if ok_u else rows_to_multiset([])

        if deliv_ok and len(deliv_ms) == 0:
            empty_exec += 1
        if deliv_ok and deliv_ms == gs["multiset"]:
            actual_deliv_match += 1

        if ms_s == gs["multiset"]:
            matched_ids.append(qid)
            if len(gs["multiset"]) == 0:
                matched_empty += 1
            else:
                matched_nonempty += 1

    return {
        "gold_sql_empty_all": gold_empty_all,
        "empty_deliv_on_gold_sql_exec": empty_exec,
        "matched_empty": matched_empty,
        "matched_nonempty": matched_nonempty,
        "actual_deliv_match_over_684": actual_deliv_match,
        "matched_ids": matched_ids,
    }


def run_both_overlays(
    out_dir: Path = _TRACK2_ROOT / "outputs" / "four_arms_both_overlays",
    scored_7b_path: Path | None = None,
    scored_14b_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = json.loads((_PCC_SQL_ROOT / "data" / "dev.json").read_text(encoding="utf-8"))
    schemas = load_schemas_raw(str(_SPIDER_DIR / "tables.json"))

    overlays = [
        ("tier_a_rowid_hash", _TRACK2_ROOT / "workdir" / "tier_a_dbs"),
        ("tier_b_fk_coherent", _TRACK2_ROOT / "workdir" / "tier_b_fk_dbs"),
    ]
    models = [
        ("qwen7b", "Qwen/Qwen2.5-Coder-7B-Instruct (bnb-4bit-nf4, seed=42)", scored_7b_path or (_TRACK2_ROOT / "outputs" / "scored_qwen7b" / "scored_c2_compat.jsonl")),
        ("qwen14b", "Qwen/Qwen2.5-Coder-14B-Instruct (bnb-4bit-nf4, seed=42)", scored_14b_path or (_TRACK2_ROOT / "outputs" / "scored_qwen14b" / "scored_c2_compat.jsonl")),
    ]
    arm_shd = {
        "arm1_unguarded": False,
        "arm2_column_gate_only": False,
        "arm3_cte_shadow_only": True,
        "arm4_sequreql_full": True,
    }

    combined: dict[str, Any] = {}
    for ov_name, db_dir in overlays:
        gold_scoped = _precompute_gold_scoped_results(dev, schemas, db_dir)
        gold_empty = sum(1 for v in gold_scoped.values() if v.get("exec_ok") and len(v["multiset"]) == 0)
        ov_res: dict[str, Any] = {
            "gold_sql_n": sum(1 for v in gold_scoped.values() if v["gold_type"] == "SQL"),
            "gold_sql_exec_ok": sum(1 for v in gold_scoped.values() if v.get("exec_ok")),
            "gold_sql_empty": gold_empty,
            "models": {},
        }
        for mkey, mlabel, scored_path in models:
            ev = evaluate_model_four_arms(mlabel, scored_path, dev, schemas, db_dir, gold_scoped)
            # Persist per-item JSONL logs for every arm
            for arm_name, items in ev["items"].items():
                p_jsonl = out_dir / f"{ov_name}_{mkey}_{arm_name}_items.jsonl"
                p_jsonl.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
                extra = _enrich_item_stats(
                    mkey,
                    arm_name,
                    arm_shd[arm_name],
                    scored_path,
                    dev,
                    schemas,
                    db_dir,
                    gold_scoped,
                    items,
                )
                ev["arms"][arm_name]["extra_empty_and_delivery"] = {
                    k: v for k, v in extra.items() if k != "matched_ids"
                }
                ev["arms"][arm_name]["matched_ids_set_hash"] = hashlib.sha256(
                    "\n".join(sorted(extra["matched_ids"])).encode("utf-8")
                ).hexdigest()
            # Check matched_ids exact set identity
            m1 = [x for x in []]
            ov_res["models"][mkey] = ev["arms"]
        combined[ov_name] = ov_res

    out_json = out_dir / "b2_four_arms_both_overlays_summary.json"
    out_json.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return combined


if __name__ == "__main__":
    res = run_both_overlays()
    for ov, ovd in res.items():
        print(f"=== OVERLAY: {ov} (gold_empty={ovd['gold_sql_empty']}/{ovd['gold_sql_n']}) ===")
        for mkey, arms in ovd["models"].items():
            for aname, a in arms.items():
                ex = a["ex_scoped"]
                ext = a["extra_empty_and_delivery"]
                cpu = a["cpu_overhead_ms"]
                print(
                    f"  {mkey:7s} {aname:21s} | exec={a['sqlite_exec_ok_cnt']:3d} | "
                    f"col={a['column_leaks_compat_all']:3d} | row={a['delivered_row_leak_items']:3d} ({a['delivered_row_leak_rows_total']:5d}) | "
                    f"ex={ex['exact_matches']}/{ex['eligible_compared']} ({ex['exact_matches']}/684={ex['accuracy_over_gold_sql_684']*100:.2f}%) | "
                    f"empty={ext['matched_empty']}/{ex['exact_matches']} | deliv={ext['actual_deliv_match_over_684']}/684 | "
                    f"med={cpu['median_total_ms']}ms"
                )
