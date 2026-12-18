"""Reproduce Sec. 5.2 paired AB/BA wall-clock latency from published raw samples (and optional live re-timing)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(ARTIFACT_ROOT / "upstream_pcc_sql"), str(ARTIFACT_ROOT / "audit_engine"), str(ARTIFACT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.prompt import load_schemas_raw  # noqa: E402
from src.phase2_paired_latency import _extract_model_queries, _summarize_distribution  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402


def _summarize_raw_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["overlay"], r["model"])].append(r)

    out: dict[str, Any] = {}
    for (ov_name, m_name), rows in sorted(grouped.items()):
        pass_both = [r for r in rows if r["arm1_verdict"] == "PASS" and r["arm4_verdict"] == "PASS"]
        refused_arm4 = [r for r in rows if r["arm4_verdict"] == "REFUSE-POLICY"]
        out.setdefault(ov_name, {})[m_name] = {
            "all_non_model_refuse": {
                "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in rows]),
                "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in rows]),
                "delta_arm4_minus_arm1_ms": _summarize_distribution([r["delta_total_ms"] for r in rows]),
                "arm4_gov_stage_ms": _summarize_distribution([r["arm4_gov_stage_ms"] for r in rows]),
            },
            "mutually_executed_pass": {
                "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in pass_both]),
                "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in pass_both]),
                "delta_arm4_minus_arm1_ms": _summarize_distribution([r["delta_total_ms"] for r in pass_both]),
                "delta_sqlite_ms": _summarize_distribution([r["delta_sqlite_ms"] for r in pass_both]),
            },
            "early_refused_arm4": {
                "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in refused_arm4]),
                "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in refused_arm4]),
                "delta_arm4_minus_arm1_ms": _summarize_distribution([r["delta_total_ms"] for r in refused_arm4]),
            },
        }
    return out


def _run_live_paired(out_raw_jsonl: Path) -> list[dict[str, Any]]:
    pcc_root = ARTIFACT_ROOT / "upstream_pcc_sql"
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    out_dir = ARTIFACT_ROOT / "outputs"
    dev = json.loads((pcc_root / "data" / "dev.json").read_text(encoding="utf-8"))
    schemas = load_schemas_raw(str(spider_dir / "tables.json"))

    overlays = [
        ("tier_a_rowid_hash", ARTIFACT_ROOT / "workdir" / "tier_a_dbs"),
        ("tier_b_fk_coherent", ARTIFACT_ROOT / "workdir" / "tier_b_fk_dbs"),
    ]
    models = [
        ("qwen7b", out_dir / "scored_qwen7b" / "scored_c2_compat.jsonl"),
        ("qwen14b", out_dir / "scored_qwen14b" / "scored_c2_compat.jsonl"),
    ]

    # 20-query warmup matching paper Sec. 5.1
    warm_rows = _extract_model_queries(models[0][1], dev)[:20]
    for r in warm_rows:
        dbp = overlays[0][1] / r["db_id"] / f"{r['db_id']}.sqlite"
        govern_and_execute(r["sql"], r["policies"], schemas[r["db_id"]], tenant_id=r["tau"], db_path=dbp, enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True)
        govern_and_execute(r["sql"], r["policies"], schemas[r["db_id"]], tenant_id=r["tau"], db_path=dbp, enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True)

    live_rows: list[dict[str, Any]] = []
    with out_raw_jsonl.open("w", encoding="utf-8") as fh:
        for ov_name, db_dir in overlays:
            for m_name, gen_path in models:
                queries = _extract_model_queries(gen_path, dev)
                for pos, q in enumerate(queries):
                    db_path = db_dir / q["db_id"] / f"{q['db_id']}.sqlite"
                    schema = schemas[q["db_id"]]
                    if pos % 2 == 0:
                        d1 = govern_and_execute(q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path, dqs_mode="spider_literal_rhs", repair_fn=None, enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True)
                        d4 = govern_and_execute(q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path, dqs_mode="spider_literal_rhs", repair_fn=None, enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True)
                    else:
                        d4 = govern_and_execute(q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path, dqs_mode="spider_literal_rhs", repair_fn=None, enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True)
                        d1 = govern_and_execute(q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path, dqs_mode="spider_literal_rhs", repair_fn=None, enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True)
                    rec = {
                        "overlay": ov_name,
                        "model": m_name,
                        "id": q["id"],
                        "db_id": q["db_id"],
                        "gold_label_type": q["gold_label_type"],
                        "order": "AB" if pos % 2 == 0 else "BA",
                        "arm1_verdict": d1.verdict,
                        "arm4_verdict": d4.verdict,
                        "arm1_total_ms": round(d1.total_cpu_ms, 6),
                        "arm4_total_ms": round(d4.total_cpu_ms, 6),
                        "delta_total_ms": round(d4.total_cpu_ms - d1.total_cpu_ms, 6),
                        "arm1_sqlite_ms": round(d1.sqlite_exec_ms, 6),
                        "arm4_sqlite_ms": round(d4.sqlite_exec_ms, 6),
                        "delta_sqlite_ms": round(d4.sqlite_exec_ms - d1.sqlite_exec_ms, 6),
                        "arm4_precheck_ms": round(d4.precheck_ms, 6),
                        "arm4_inject_ms": round(d4.shadow_inject_ms, 6),
                        "arm4_postcheck_ms": round(d4.postcheck_ms, 6),
                        "arm4_gov_stage_ms": round(d4.precheck_ms + d4.shadow_inject_ms + d4.postcheck_ms, 6),
                    }
                    live_rows.append(rec)
                    fh.write(json.dumps(rec) + "\n")
    return live_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Sec. 5.2 latency from published raw samples and optional live execution.")
    parser.add_argument("--mode", choices=("published", "live", "both"), default="both")
    args = parser.parse_args()

    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"bootstrap_seed": 20261216, "bootstrap_iterations": 2000}

    if args.mode in ("published", "both"):
        raw_pub = [
            json.loads(l)
            for l in (ARTIFACT_ROOT / "cached_outputs" / "published_paired_latency_items.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        summary["published_raw_sample_count"] = len(raw_pub)
        summary["from_published_raw_samples"] = _summarize_raw_records(raw_pub)

    if args.mode in ("live", "both"):
        live_path = out_dir / "live_paired_latency_items.jsonl"
        t0 = time.perf_counter()
        raw_live = _run_live_paired(live_path)
        summary["live_benchmark_wall_sec"] = round(time.perf_counter() - t0, 3)
        summary["live_raw_sample_count"] = len(raw_live)
        summary["from_live_measurement"] = _summarize_raw_records(raw_live)

    (out_dir / "sec5_latency_verified.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
