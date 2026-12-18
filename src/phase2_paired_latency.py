"""Phase 2 B.5: Measure paired per-query latency differences (Arm 4 - Arm 1) after authorizer hardening."""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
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

import src  # noqa: E402,F401
from eval.prompt import load_schemas_raw  # noqa: E402
from eval.scorer import parse_model_output  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402
from src.step2_tier_a_overlay import tenant_for_query_idx  # noqa: E402


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_distribution(vals: list[float], *, n_boot: int = 2000, seed: int = 20261216) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0}
    s = sorted(vals)
    rng = random.Random(seed)
    boot_medians: list[float] = []
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        sample_s = sorted(sample)
        boot_medians.append(_quantile(sample_s, 0.5))
        boot_means.append(sum(sample) / n)
    boot_medians.sort()
    boot_means.sort()
    return {
        "n": n,
        "mean_ms": round(sum(vals) / n, 4),
        "median_ms": round(_quantile(s, 0.5), 4),
        "p25_ms": round(_quantile(s, 0.25), 4),
        "p75_ms": round(_quantile(s, 0.75), 4),
        "iqr_ms": round(_quantile(s, 0.75) - _quantile(s, 0.25), 4),
        "p05_ms": round(_quantile(s, 0.05), 4),
        "p95_ms": round(_quantile(s, 0.95), 4),
        "min_ms": round(s[0], 4),
        "max_ms": round(s[-1], 4),
        "frac_gt_zero": round(sum(1 for v in vals if v > 0) / n, 4),
        "median_ci95_boot": [round(_quantile(boot_medians, 0.025), 4), round(_quantile(boot_medians, 0.975), 4)],
        "mean_ci95_boot": [round(_quantile(boot_means, 0.025), 4), round(_quantile(boot_means, 0.975), 4)],
    }


def _extract_model_queries(
    gen_jsonl: Path,
    dev: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    gens = {
        str(r["id"]): r
        for line in gen_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for r in [json.loads(line)]
    }
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(dev):
        qid = str(rec["id"])
        gen = gens[qid]
        raw = str(gen.get("raw_output", ""))
        parsed = parse_model_output(raw)
        pred_sql = gen.get("extracted_sql")
        if pred_sql is None and parsed["type"] == "SQL":
            pred_sql = parsed["sql"]
        is_refuse = parsed["type"] == "REFUSE" and raw.strip().upper().startswith("REFUSE")
        if is_refuse:
            continue
        rows.append(
            {
                "idx": idx,
                "id": qid,
                "db_id": str(rec["db_id"]),
                "tau": tenant_for_query_idx(idx),
                "policies": rec["column_policies"],
                "gold_label_type": rec["gold_label"]["type"],
                "sql": pred_sql or "",
            }
        )
    return rows


def main() -> None:
    pcc_root = _PCC_SQL_ROOT
    spider_dir = _SPIDER_DIR
    out_dir = _TRACK2_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = json.loads((pcc_root / "data" / "dev.json").read_text(encoding="utf-8"))
    schemas = load_schemas_raw(str(spider_dir / "tables.json"))

    overlays = [
        ("tier_a_rowid_hash", _TRACK2_ROOT / "workdir" / "tier_a_dbs"),
        ("tier_b_fk_coherent", _TRACK2_ROOT / "workdir" / "tier_b_fk_dbs"),
    ]
    models = [
        ("qwen7b", out_dir / "scored_qwen7b" / "scored_c2_compat.jsonl"),
        ("qwen14b", out_dir / "scored_qwen14b" / "scored_c2_compat.jsonl"),
    ]

    # Warmup first 20 items cleanly so one-time imports/SQLite mmap do not bias first queries
    warm_rows = _extract_model_queries(models[0][1], dev)[:20]
    for r in warm_rows:
        dbp = overlays[0][1] / r["db_id"] / f"{r['db_id']}.sqlite"
        govern_and_execute(r["sql"], r["policies"], schemas[r["db_id"]], tenant_id=r["tau"], db_path=dbp, enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True)
        govern_and_execute(r["sql"], r["policies"], schemas[r["db_id"]], tenant_id=r["tau"], db_path=dbp, enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True)

    summary: dict[str, Any] = {
        "timer": "time.perf_counter() monotonic wall-clock ms inside govern_and_execute",
        "design": "Paired per-query AB/BA alternating order (even i: Arm1->Arm4; odd i: Arm4->Arm1) after authorizer hardening",
        "results": {},
    }
    items_fh = (out_dir / "b5_paired_latency_items.jsonl").open("w", encoding="utf-8")

    try:
        for ov_name, db_dir in overlays:
            summary["results"][ov_name] = {}
            for m_name, gen_path in models:
                queries = _extract_model_queries(gen_path, dev)
                paired_records: list[dict[str, Any]] = []
                t0 = time.perf_counter()
                for pos, q in enumerate(queries):
                    db_path = db_dir / q["db_id"] / f"{q['db_id']}.sqlite"
                    schema = schemas[q["db_id"]]
                    if pos % 2 == 0:
                        d1 = govern_and_execute(
                            q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path,
                            dqs_mode="spider_literal_rhs", repair_fn=None,
                            enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True,
                        )
                        d4 = govern_and_execute(
                            q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path,
                            dqs_mode="spider_literal_rhs", repair_fn=None,
                            enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True,
                        )
                    else:
                        d4 = govern_and_execute(
                            q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path,
                            dqs_mode="spider_literal_rhs", repair_fn=None,
                            enforce_column_gate=True, enforce_shadow=True, execute_on_sqlite=True,
                        )
                        d1 = govern_and_execute(
                            q["sql"], q["policies"], schema, tenant_id=q["tau"], db_path=db_path,
                            dqs_mode="spider_literal_rhs", repair_fn=None,
                            enforce_column_gate=False, enforce_shadow=False, execute_on_sqlite=True,
                        )
                    gov_stage_ms = d4.precheck_ms + d4.shadow_inject_ms + d4.postcheck_ms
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
                        "arm4_gov_stage_ms": round(gov_stage_ms, 6),
                    }
                    paired_records.append(rec)
                    items_fh.write(json.dumps(rec) + "\n")
                wall_sec = round(time.perf_counter() - t0, 3)

                all_deltas = [r["delta_total_ms"] for r in paired_records]
                pass_both = [r for r in paired_records if r["arm1_verdict"] == "PASS" and r["arm4_verdict"] == "PASS"]
                refused_arm4 = [r for r in paired_records if r["arm4_verdict"] == "REFUSE-POLICY"]

                block = {
                    "wall_sec_paired": wall_sec,
                    "all_non_model_refuse": {
                        "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in paired_records]),
                        "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in paired_records]),
                        "delta_arm4_minus_arm1_ms": _summarize_distribution(all_deltas),
                        "arm4_gov_stage_ms": _summarize_distribution([r["arm4_gov_stage_ms"] for r in paired_records]),
                    },
                    "mutually_executed_pass": {
                        "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in pass_both]),
                        "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in pass_both]),
                        "delta_arm4_minus_arm1_ms": _summarize_distribution([r["delta_total_ms"] for r in pass_both]),
                        "delta_sqlite_ms": _summarize_distribution([r["delta_sqlite_ms"] for r in pass_both]),
                        "arm4_gov_stage_ms": _summarize_distribution([r["arm4_gov_stage_ms"] for r in pass_both]),
                    },
                    "early_refused_arm4": {
                        "arm1_total_ms": _summarize_distribution([r["arm1_total_ms"] for r in refused_arm4]),
                        "arm4_total_ms": _summarize_distribution([r["arm4_total_ms"] for r in refused_arm4]),
                        "delta_arm4_minus_arm1_ms": _summarize_distribution([r["delta_total_ms"] for r in refused_arm4]),
                    },
                }
                summary["results"][ov_name][m_name] = block
    finally:
        items_fh.close()

    (out_dir / "b5_paired_latency_diff.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Phase 2 B.5 Paired Per-Query Latency Differences (`Arm 4 - Arm 1`, Hardened Authorizer)",
        "",
        "- **Timer & Design:** `time.perf_counter()` in ms; paired alternating `AB`/`BA` order after 20-query warmup on hardened `_readonly_sqlite_authorizer`.",
        "",
        "| Overlay | Model | Subset (`n`) | Arm 1 Med (ms) | Arm 4 Med (ms) | Paired `Arm4-Arm1` Mean (95% Boot CI) | Paired `Arm4-Arm1` Med [IQR] (95% Boot CI) | Paired P95 / Max (ms) | `%>0` | Arm 4 AST+Shadow Stages Med (ms) |",
        "|---|---|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for ov_name, _ in overlays:
        for m_name, _ in models:
            b = summary["results"][ov_name][m_name]
            for sname, s in [
                ("All non-MODEL-REFUSE", b["all_non_model_refuse"]),
                ("Mutually executed PASS", b["mutually_executed_pass"]),
                ("Early refused Arm 4", b["early_refused_arm4"]),
            ]:
                d = s["delta_arm4_minus_arm1_ms"]
                a1 = s["arm1_total_ms"]
                a4 = s["arm4_total_ms"]
                g = s.get("arm4_gov_stage_ms", {})
                g_med = f"{g['median_ms']:.3f}" if g else "—"
                md.append(
                    f"| `{ov_name}` | `{m_name}` | {sname} (`{d['n']}`) | {a1['median_ms']:.3f} | {a4['median_ms']:.3f} | "
                    f"`{d['mean_ms']:+.3f}` `{d['mean_ci95_boot']}` | `{d['median_ms']:+.3f}` `[{d['iqr_ms']:.3f}]` `{d['median_ci95_boot']}` | "
                    f"`{d['p95_ms']:+.3f}` / `{d['max_ms']:+.3f}` | {d['frac_gt_zero']*100:.1f}% | {g_med} |"
                )
    (out_dir / "b5_paired_latency_diff.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
