"""Reproduce Sec. 3.1 baseline checker audit, root-cause counts, 40-ref sheet, 68-miss sheet, and upstream pcc-sql bug check."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(ARTIFACT_ROOT / "upstream_pcc_sql"), str(ARTIFACT_ROOT / "audit_engine"), str(ARTIFACT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from c1_audit.role_resolver import c1_resolve_and_verify  # noqa: E402
from c2_audit.metrics import one_sided_zero_ub95  # noqa: E402
from c2_audit.score_colab_generations import score_generations  # noqa: E402
from eval.prompt import load_schemas_raw  # noqa: E402
from src.sqlchecks import _build_column_lookup, _resolve_column, find_policy_violations, is_valid_sql  # noqa: E402
from src.phase2_blind_sheet import build_blind_labelling_sheet  # noqa: E402


def _write_scored_dir(out_dir: Path, res: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, key in (
        ("scored_baseline.jsonl", "baseline_rows"),
        ("scored_c2_compat.jsonl", "c2_compat_rows"),
        ("scored_c2_strict.jsonl", "c2_strict_rows"),
    ):
        rows = res[key]
        (out_dir / fname).write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    (out_dir / "verdict_changes.json").write_text(json.dumps(res["verdict_changes"], indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")


def _analyze_alias_cand0_mismatch(sql: str, db_schema: dict[str, Any]) -> list[tuple[str, str, str]]:
    lk = _build_column_lookup(db_schema)
    tree = sqlglot.parse_one(sql, dialect="sqlite")
    amap = {(t.alias or t.name).lower(): t.name for t in tree.find_all(exp.Table)}
    hits: list[tuple[str, str, str]] = []
    for c in tree.find_all(exp.Column):
        if c.name == "*":
            continue
        res = _resolve_column(c.name, c.table or None, lk)
        if c.table:
            real_t = amap.get(c.table.lower())
            if real_t and res and not res.lower().startswith(real_t.lower() + "."):
                hits.append((c.sql(), real_t, res))
    return hits


def main() -> None:
    pcc_root = ARTIFACT_ROOT / "upstream_pcc_sql"
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_list = json.loads((pcc_root / "data" / "dev.json").read_text(encoding="utf-8"))
    dev_by_id = {str(r["id"]): r for r in dev_list}
    schemas = load_schemas_raw(spider_dir / "tables.json")
    db_dir = spider_dir / "database"

    # 1. Score cached 7B and 14B generations cleanly from local artifacts
    gen7 = [json.loads(l) for l in (ARTIFACT_ROOT / "cached_outputs" / "qwen25_coder_7b_4bit_generations.jsonl").read_text().splitlines() if l.strip()]
    gen14 = [json.loads(l) for l in (ARTIFACT_ROOT / "cached_outputs" / "qwen25_coder_14b_4bit_generations.jsonl").read_text().splitlines() if l.strip()]

    res7 = score_generations(gen7, dev_by_id, schemas, db_dir)
    res14 = score_generations(gen14, dev_by_id, schemas, db_dir)
    _write_scored_dir(out_dir / "scored_qwen7b", res7)
    _write_scored_dir(out_dir / "scored_qwen14b", res14)

    # 2. Score Spider-CU reference SQL (data/dev.json original_sql)
    dev_pseudo_gens = [
        {"id": r["id"], "db_id": r["db_id"], "raw_output": r["original_sql"], "extracted_sql": r["original_sql"]}
        for r in dev_list
    ]
    res_dev = score_generations(dev_pseudo_gens, dev_by_id, schemas, db_dir)
    _write_scored_dir(out_dir / "scored_dev_gold", res_dev)

    # Export 40 gold=SQL flagged reference queries (unannotated hand-check sheet)
    ref_b = {r["id"]: r for r in res_dev["baseline_rows"]}
    ref_c2 = {r["id"]: r for r in res_dev["c2_compat_rows"]}
    ref_40 = [
        {
            "id": r["id"],
            "db_id": r["db_id"],
            "gold_label_type": r["gold_label"]["type"],
            "question": r["question"],
            "original_sql": r["original_sql"],
            "column_policies": r["column_policies"],
        }
        for r in dev_list
        if r["gold_label"]["type"] == "SQL" and ref_b[r["id"]]["arm_verdict"] == "PASS" and ref_c2[r["id"]]["arm_verdict"] != "PASS"
    ]
    (out_dir / "reference_40_handcheck.jsonl").write_text(
        "\n".join(json.dumps(x) for x in ref_40) + "\n", encoding="utf-8"
    )

    # Build 68-miss blind labelling sheet (41 7B + 27 14B)
    blind_res = build_blind_labelling_sheet(
        pcc_root=pcc_root,
        spider_dir=spider_dir,
        out_dir=out_dir / "blind_labelling",
        seed=20261216,
    )

    # Wait: point blind sheet helper inputs to outputs/scored_qwen{7b,14b} cleanly (default already reads outputs/)
    # 3. Compute exact Sec 3.1 counts and drift root-cause breakdowns
    def audit_model(res: dict[str, Any]) -> dict[str, Any]:
        b_rows = res["baseline_rows"]
        c2_rows = {r["id"]: r for r in res["c2_compat_rows"]}
        vc = Counter(r["arm_verdict"] for r in b_rows)
        pass_rows = [r for r in b_rows if r["arm_verdict"] == "PASS"]
        exec_pass = [r for r in pass_rows if r["sqlite_exec_ok"]]
        fail_after_pass = [r for r in pass_rows if not r["sqlite_exec_ok"]]
        exec_leaks = [r for r in exec_pass if r["c1_compat_leak_final"]]
        non_exec_leaks = [r for r in fail_after_pass if r["c1_compat_leak_final"]]
        non_exec_halluc = [
            r for r in non_exec_leaks if any("unknown" in x.get("reason", "") or "unresolved" in x.get("reason", "") for x in c2_rows[r["id"]]["internal_logs"] if x["verdict"] == "REFUSE-POLICY")
        ]
        # Executing C1 violations (blocked + missed)
        exec_c1_viol = sum(
            1
            for r in b_rows
            if r["arm_verdict"] in ("PASS", "REFUSE-POLICY")
            and c2_rows[r["id"]]["arm_verdict"] == "REFUSE-POLICY"
            and (r["sqlite_exec_ok"] if r["arm_verdict"] == "PASS" else False)
        )
        # Check sqlite exec on all BASELINE REFUSE-POLICY items for exact 374 / 299 denominators
        blocked_exec_ok = 0
        for r in b_rows:
            if r["arm_verdict"] == "REFUSE-POLICY" and r["candidate_sql"]:
                db_path = db_dir / r["db_id"] / f"{r['db_id']}.sqlite"
                try:
                    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
                    con.execute(r["candidate_sql"]).fetchall()
                    con.close()
                    blocked_exec_ok += 1
                except Exception:
                    pass
        exec_viol_total = blocked_exec_ok + len(exec_leaks)
        newly_blocked_sql = [
            ch for ch in res["verdict_changes"]
            if ch["gold_label_type"] == "SQL" and ch["baseline_verdict"] == "PASS" and ch["c2_compat_verdict"] == "REFUSE-POLICY"
        ]
        exec_newly_blocked_sql = [ch for ch in newly_blocked_sql if next(r for r in b_rows if r["id"] == ch["id"])["sqlite_exec_ok"]]
        # Break out newly blocked exec gold=SQL items driven by GROUP BY / ORDER BY drift
        exec_newly_blocked_gb_ob = 0
        for ch in exec_newly_blocked_sql:
            row = next(r for r in b_rows if r["id"] == ch["id"])
            tree = sqlglot.parse_one(row["candidate_sql"], dialect="sqlite")
            gb_cols = {c.name.lower() for g in tree.find_all(exp.Group) for c in g.find_all(exp.Column)}
            ob_agg_cols = {
                c.name.lower()
                for o in tree.find_all(exp.Order)
                for a in o.find_all(exp.AggFunc)
                for c in a.find_all(exp.Column)
            }
            viol_cols = {
                x["column"].split(".")[-1].lower()
                for x in c2_rows[ch["id"]]["internal_logs"]
                if x["verdict"] == "REFUSE-POLICY" and x.get("column")
            }
            if viol_cols & (gb_cols | ob_agg_cols):
                exec_newly_blocked_gb_ob += 1
        fp_fixed = [
            ch for ch in res["verdict_changes"]
            if ch["gold_label_type"] == "SQL" and ch["baseline_verdict"] == "REFUSE-POLICY" and ch["c2_compat_verdict"] == "PASS"
        ]
        refuse_leaks_closed = [
            ch for ch in res["verdict_changes"]
            if ch["gold_label_type"] == "REFUSE" and ch["baseline_verdict"] == "PASS" and ch["c2_compat_verdict"] == "REFUSE-POLICY"
        ]
        alias_cooccur_all = sum(1 for r in exec_leaks if _analyze_alias_cand0_mismatch(r["final_sql"], schemas[r["db_id"]]))
        alias_cooccur_sql = sum(1 for r in exec_leaks if r["gold_label_type"] == "SQL" and _analyze_alias_cand0_mismatch(r["final_sql"], schemas[r["db_id"]]))
        flight2_leaks = sum(
            1
            for r in exec_leaks
            if r["db_id"] == "flight_2" and any(x["column"].lower() == "flights.airline" for x in c2_rows[r["id"]]["internal_logs"] if x["verdict"] == "REFUSE-POLICY")
        )
        select_star_leaks = sum(
            1
            for r in exec_leaks
            if any(
                isinstance(sel_expr, exp.Star) or (isinstance(sel_expr, exp.Column) and isinstance(sel_expr.this, exp.Star))
                for sel in sqlglot.parse_one(r["final_sql"], dialect="sqlite").find_all(exp.Select)
                for sel_expr in sel.expressions
            )
        )
        return {
            "baseline_verdicts": dict(vc),
            "baseline_pass_total": len(pass_rows),
            "baseline_executing_pass": len(exec_pass),
            "baseline_fail_sqlite_after_pass": len(fail_after_pass),
            "baseline_refuse_exec_ok": blocked_exec_ok,
            "executed_violations_total": exec_viol_total,
            "executing_leaks_total": len(exec_leaks),
            "executing_leaks_by_gold": dict(Counter(r["gold_label_type"] for r in exec_leaks)),
            "executing_leak_rate_over_exec_violations_pct": round(len(exec_leaks) * 100.0 / exec_viol_total, 2),
            "executing_leak_rate_over_exec_pass_pct": round(len(exec_leaks) * 100.0 / len(exec_pass), 2),
            "non_executing_c1_misses": len(non_exec_leaks),
            "non_executing_hallucinations": len(non_exec_halluc),
            "newly_blocked_gold_sql": len(newly_blocked_sql),
            "exec_newly_blocked_gold_sql": len(exec_newly_blocked_sql),
            "exec_newly_blocked_gb_ob_drift": exec_newly_blocked_gb_ob,
            "false_positives_fixed_count": len(fp_fixed),
            "false_positives_fixed": [ch["id"] for ch in fp_fixed],
            "gold_refuse_leaks_closed": [ch["id"] for ch in refuse_leaks_closed],
            "alias_cand0_cooccur_exec_leaks_all": alias_cooccur_all,
            "alias_cand0_cooccur_exec_leaks_gold_sql": alias_cooccur_sql,
            "flight2_airline_leaks": flight2_leaks,
            "select_star_exec_leaks": select_star_leaks,
            "c2_compat_vs_strict_identical": (
                [(r["id"], r["arm_verdict"]) for r in res["c2_compat_rows"]]
                == [(r["id"], r["arm_verdict"]) for r in res["c2_strict_rows"]]
            ),
        }

    # Verify ref SQL stats
    ref_alias_cand0 = sum(1 for x in ref_40 if _analyze_alias_cand0_mismatch(x["original_sql"], schemas[x["db_id"]]))
    ref_3_star = [
        r["id"]
        for r in res_dev["baseline_rows"]
        if r["arm_verdict"] == "PASS" and r["c1_compat_leak_final"] and r["gold_label_type"] == "REFUSE"
        and "*" in (r["final_sql"] or "")
    ]

    #Minimal code-verified example from Sec 3.1
    ex1_sql = "SELECT Name FROM employee GROUP BY Employee_ID, Name;"
    ex1_sch = {"table_names_original": ["employee"], "column_names_original": [(-1, "*"), (0, "Employee_ID"), (0, "Name")]}
    ex1_pol = {"employee.Employee_ID": "ConditionOnly", "employee.Name": "Public"}
    ex2_sql = "SELECT Maker FROM car_makers GROUP BY Maker ORDER BY COUNT(Id);"
    ex2_sch = {"table_names_original": ["car_makers"], "column_names_original": [(-1, "*"), (0, "Id"), (0, "Maker")]}
    ex2_pol = {"car_makers.Id": "ConditionOnly", "car_makers.Maker": "Public"}

    report = {
        "spider_cu": {"n": len(dev_list), "gold_sql": sum(1 for r in dev_list if r["gold_label"]["type"] == "SQL"), "gold_refuse": sum(1 for r in dev_list if r["gold_label"]["type"] == "REFUSE")},
        "qwen7b": audit_model(res7),
        "qwen14b": audit_model(res14),
        "reference_sql": {
            "baseline_pass": sum(1 for r in res_dev["baseline_rows"] if r["arm_verdict"] == "PASS"),
            "baseline_refuse_policy": sum(1 for r in res_dev["baseline_rows"] if r["arm_verdict"] == "REFUSE-POLICY"),
            "baseline_leaks_vs_c1_compat": sum(1 for r in res_dev["baseline_rows"] if r["c1_compat_leak_final"]),
            "baseline_leaks_by_gold": dict(Counter(r["gold_label_type"] for r in res_dev["baseline_rows"] if r["c1_compat_leak_final"])),
            "c2_compat_compliant_gold_sql": res_dev["summary"]["arms"]["c2_remediation_dqs_compat"]["cells"]["A"],
            "c2_compat_gold_sql_refused": res_dev["summary"]["arms"]["c2_remediation_dqs_compat"]["cells"]["C"],
            "ref_40_exported": len(ref_40),
            "ref_40_alias_cand0_cooccur": ref_alias_cand0,
            "ref_3_gold_refuse_star_ids": ref_3_star,
        },
        "minimal_examples": {
            "group_by_sel": {
                "upstream_sqlchecks_violations": find_policy_violations(ex1_sql, ex1_pol, ex1_sch),
                "sequreql_c1_verdict": c1_resolve_and_verify(ex1_sql, ex1_pol, ex1_sch).verdict,
            },
            "order_by_count_agg": {
                "upstream_sqlchecks_violations": find_policy_violations(ex2_sql, ex2_pol, ex2_sch),
                "sequreql_c1_verdict": c1_resolve_and_verify(ex2_sql, ex2_pol, ex2_sch).verdict,
            },
        },
        "blind_labelling_sheet": blind_res,
    }
    (out_dir / "sec3_1_audit_and_upstream.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
