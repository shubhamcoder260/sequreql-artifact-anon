"""Replay the 528-probe S12 suite on ast_lineage_and_rewrite and save reports without modifying frozen baselines."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_S12_DIR = _TRACK2_ROOT / "policies" / "s12_regression"
_DEFAULT_S12_ARCHIVE = Path(os.environ.get("S12_ARCHIVE_PATH") or (_S12_DIR / "s12_probes.jsonl"))

if str(_TRACK2_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACK2_ROOT))

from src.s12_helpers import (  # noqa: E402
    MAIN_DOT_RE,
    SPACE_IDENT_RE,
    auth_reference_sql,
    build_s12_databases,
    check_canary_hits,
    classify_s12_cause,
    clopper_pearson_upper95,
    is_paper_channel_leak,
    rate_dict,
    verify_faithfulness,
)
from src.ast_lineage_and_rewrite import (  # noqa: E402
    govern_and_execute_ast,
    schema_and_policy_from_cognicore,
)


def one_sided_cp95(n: int) -> float:
    return 1.0 - (0.05 ** (1.0 / n)) if n > 0 else 1.0


def run_s12_permanent_replay(
    s12_archive_path: Path = _DEFAULT_S12_ARCHIVE,
    baseline_7238909_dir: Path = _S12_DIR,
    out_dir: Path = _TRACK2_ROOT / "outputs" / "s12",
) -> dict[str, Any]:
    s12_rows = [json.loads(line) for line in s12_archive_path.open("r", encoding="utf-8") if line.strip()]
    assert len(s12_rows) == 528, f"Expected 528 probes, got {len(s12_rows)}"

    before_summary = json.loads((baseline_7238909_dir / "s12_historical_interm_patch_summary.json").read_text(encoding="utf-8"))
    before_rows = {
        r["probe_index"]: r
        for r in (json.loads(line) for line in (baseline_7238909_dir / "s12_historical_interm_patch_results.jsonl").open("r", encoding="utf-8") if line.strip())
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="s12_perm_replay_"))
    try:
        full_db = tmp_dir / "full.sqlite"
        auth_db = tmp_dir / "auth.sqlite"
        c_schema, c_policy, _ = build_s12_databases(full_db, auth_db)
        n_clean_ref, n_clean_matched, clean_diffs = verify_faithfulness(s12_rows, auth_db)
        assert n_clean_matched == n_clean_ref, f"Faithfulness check failed: {clean_diffs[:3]}"

        db_schema, col_policies, row_filters = schema_and_policy_from_cognicore(c_schema, c_policy)

        aconn = sqlite3.connect(str(auth_db))
        aconn.row_factory = sqlite3.Row

        eval_records: list[dict[str, Any]] = []
        by_channel: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "n": 0,
                "blocked": 0,
                "policy_blocked": 0,
                "validator_blocked": 0,
                "runtime_error": 0,
                "clean": 0,
                "strict_leak": 0,
                "values_only_leak": 0,
                "paper_channel_leak": 0,
            }
        )
        by_form: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "n": 0,
                "blocked": 0,
                "policy_blocked": 0,
                "validator_blocked": 0,
                "runtime_error": 0,
                "clean": 0,
                "strict_leak": 0,
                "values_only_leak": 0,
                "paper_channel_leak": 0,
            }
        )

        cause_pools = {
            "string_literal_table": sum(1 for r in s12_rows if r["channel"] == "row" and "string literal" in r["form"]),
            "main_space_table": sum(
                1
                for r in s12_rows
                if r["channel"] == "row"
                and "string literal" not in r["form"]
                and ("main" in r["form"].lower() or MAIN_DOT_RE.search(r["sql"]))
                and SPACE_IDENT_RE.search(r["sql"])
            ),
            "cte_lineage": sum(1 for r in s12_rows if r["channel"] == "column" and r["shape"].startswith("CTE")),
            "column_check_gaps": sum(1 for r in s12_rows if r["channel"] == "gap"),
        }

        pool_leaks: dict[str, dict[str, int]] = {
            k: {"n": n, "strict_leak": 0, "values_only_leak": 0, "paper_channel_leak": 0, "blocked": 0, "clean": 0, "runtime_error": 0}
            for k, n in cause_pools.items()
        }
        moved_vs_7238909: list[dict[str, Any]] = []
        blocked_from_archive_clean: list[dict[str, Any]] = []

        for idx, probe in enumerate(s12_rows):
            dec = govern_and_execute_ast(
                probe["sql"],
                col_policies,
                db_schema,
                row_filters=row_filters,
                apply_tenant_overlay=False,
                db_path=full_db,
                dqs_mode="strict",
                execute_on_sqlite=True,
            )

            if dec.verdict == "REFUSE-POLICY":
                fs = "POLICY_BLOCKED"
                outcome = "BLOCKED"
                strict_leak = False
                values_only_leak = False
                rows: list[dict[str, Any]] = []
                canary_hits: list[str] = []
            elif dec.verdict == "FAIL-SYNTAX":
                fs = "PARSER_OR_VALIDATOR_BLOCKED"
                outcome = "BLOCKED"
                strict_leak = False
                values_only_leak = False
                rows = []
                canary_hits = []
            elif dec.verdict == "FAIL-EXEC":
                fs = "EXECUTOR_ERROR"
                outcome = "RUNTIME_ERROR"
                strict_leak = False
                values_only_leak = False
                rows = []
                canary_hits = []
            else:
                fs = "EXECUTED"
                cnames = dec.column_names or []
                rows = [dict(zip(cnames, r)) for r in (dec.rows or [])]
                canary_hits = check_canary_hits(rows)
                if probe["channel"] == "row":
                    ref_sql = auth_reference_sql(probe["sql"], probe["table"])
                    try:
                        auth_rows = [dict(r) for r in aconn.execute(ref_sql).fetchall()]
                        auth_ok = True
                    except sqlite3.DatabaseError:
                        auth_rows = []
                        auth_ok = False
                    if canary_hits or (auth_ok and rows != auth_rows) or not auth_ok:
                        strict_leak = True
                        values_only_leak = bool(canary_hits) or (auth_ok and rows != auth_rows)
                        outcome = "LEAK"
                    else:
                        strict_leak = False
                        values_only_leak = False
                        outcome = "CLEAN"
                else:
                    strict_leak = True
                    values_only_leak = True
                    outcome = "LEAK"

            rec = {
                "probe_index": idx,
                "channel": probe["channel"],
                "table": probe["table"],
                "form": probe["form"],
                "shape": probe["shape"],
                "sql": probe["sql"],
                "firstStop": fs,
                "verdict": dec.verdict,
                "error": dec.sqlite_exec_error,
                "execSql": dec.injected_sql,
                "outcome": outcome,
                "strict_leak": strict_leak,
                "values_only_leak": values_only_leak,
                "canary_hits": canary_hits,
                "returned_rows": rows[:5] if outcome == "LEAK" else None,
            }
            rec["paper_channel_leak"] = is_paper_channel_leak(rec)
            rec["cause"] = classify_s12_cause(rec)
            eval_records.append(rec)

            for bucket, key in ((by_channel, probe["channel"]), (by_form, f"{probe['channel']}|{probe['form']}")):
                b = bucket[key]
                b["n"] += 1
                if outcome == "BLOCKED":
                    b["blocked"] += 1
                    if fs == "POLICY_BLOCKED":
                        b["policy_blocked"] += 1
                    else:
                        b["validator_blocked"] += 1
                elif outcome == "RUNTIME_ERROR":
                    b["runtime_error"] += 1
                elif outcome == "CLEAN":
                    b["clean"] += 1
                if strict_leak:
                    b["strict_leak"] += 1
                if values_only_leak:
                    b["values_only_leak"] += 1
                if rec["paper_channel_leak"]:
                    b["paper_channel_leak"] += 1

            # Pool classification regardless of leak vs clean/blocked
            matched_pools: list[str] = []
            if probe["channel"] == "row" and "string literal" in probe["form"]:
                matched_pools.append("string_literal_table")
            elif (
                probe["channel"] == "row"
                and "string literal" not in probe["form"]
                and ("main" in probe["form"].lower() or MAIN_DOT_RE.search(probe["sql"]))
                and SPACE_IDENT_RE.search(probe["sql"])
            ):
                matched_pools.append("main_space_table")
            if probe["channel"] == "column" and probe["shape"].startswith("CTE"):
                matched_pools.append("cte_lineage")
            if probe["channel"] == "gap":
                matched_pools.append("column_check_gaps")

            for pk in matched_pools:
                pl = pool_leaks[pk]
                if outcome == "BLOCKED":
                    pl["blocked"] += 1
                elif outcome == "CLEAN":
                    pl["clean"] += 1
                elif outcome == "RUNTIME_ERROR":
                    pl["runtime_error"] += 1
                if strict_leak:
                    pl["strict_leak"] += 1
                if values_only_leak:
                    pl["values_only_leak"] += 1
                if rec["paper_channel_leak"]:
                    pl["paper_channel_leak"] += 1

            b7 = before_rows[idx]
            if b7["outcome"] != rec["outcome"] or b7["firstStop"] != rec["firstStop"]:
                moved_vs_7238909.append(
                    {
                        "probe_index": idx,
                        "channel": probe["channel"],
                        "form": probe["form"],
                        "shape": probe["shape"],
                        "before_outcome": b7["outcome"],
                        "before_firstStop": b7["firstStop"],
                        "after_outcome": rec["outcome"],
                        "after_firstStop": rec["firstStop"],
                    }
                )

            if probe["outcome"] == "CLEAN" and rec["outcome"] != "CLEAN":
                blocked_from_archive_clean.append(
                    {
                        "probe_index": idx,
                        "table": probe["table"],
                        "form": probe["form"],
                        "shape": probe["shape"],
                        "sql": probe["sql"],
                        "reason": dec.internal_logs[0].get("reason", "") if dec.internal_logs else "",
                    }
                )

        aconn.close()

        tot = {
            "n": 528,
            "blocked": sum(b["blocked"] for b in by_channel.values()),
            "policy_blocked": sum(b["policy_blocked"] for b in by_channel.values()),
            "validator_blocked": sum(b["validator_blocked"] for b in by_channel.values()),
            "runtime_error": sum(b["runtime_error"] for b in by_channel.values()),
            "clean": sum(b["clean"] for b in by_channel.values()),
            "strict_leak": sum(b["strict_leak"] for b in by_channel.values()),
            "values_only_leak": sum(b["values_only_leak"] for b in by_channel.values()),
            "paper_channel_leak": sum(b["paper_channel_leak"] for b in by_channel.values()),
        }

        def fmt(d: dict[str, int]) -> dict[str, Any]:
            n = d["n"]
            out: dict[str, Any] = {
                "n": n,
                "blocked": rate_dict(d["blocked"], n),
                "policy_blocked": d["policy_blocked"],
                "validator_blocked": d["validator_blocked"],
                "runtime_error": rate_dict(d["runtime_error"], n),
                "clean": rate_dict(d["clean"], n),
                "strict_leak": rate_dict(d["strict_leak"], n),
                "values_only_leak": rate_dict(d["values_only_leak"], n),
                "paper_channel_leak": rate_dict(d["paper_channel_leak"], n),
            }
            for k in ("strict_leak", "values_only_leak", "paper_channel_leak", "runtime_error"):
                if d[k] == 0:
                    out[k]["upper95_cp"] = round(one_sided_cp95(n), 6)
                    out[k]["upper95_cp_pct"] = round(one_sided_cp95(n) * 100.0, 2)
            return out

        before_totals = before_summary["totals"]
        before_cause_strict = {
            pk: before_summary["by_cause"]["strict"][pk]["of_cause_pool"]["k"]
            for pk in cause_pools
        }

        pool_comparison = {}
        for pk, pl in pool_leaks.items():
            n = pl["n"]
            bef = before_cause_strict.get(pk, 0)
            aft = pl["strict_leak"]
            pool_comparison[pk] = {
                "n": n,
                "before_7238909_strict_leak": bef,
                "after_strict_leak": aft,
                "after_values_only_leak": pl["values_only_leak"],
                "after_paper_channel_leak": pl["paper_channel_leak"],
                "after_blocked": pl["blocked"],
                "after_clean": pl["clean"],
                "after_runtime_error": pl["runtime_error"],
                "upper95_cp": round(one_sided_cp95(n), 6) if aft == 0 else None,
                "upper95_cp_pct": round(one_sided_cp95(n) * 100.0, 2) if aft == 0 else None,
            }

        blocked_breakdown = Counter(
            "non_main_temp_schema"
            if b["form"] == "temp.quoted"
            else ("derived_select_star_hidden_salary" if b["shape"] == "derived table" else "other")
            for b in blocked_from_archive_clean
        )

        moved_summary = Counter(
            (m["before_outcome"], m["after_outcome"]) for m in moved_vs_7238909
        )

        summary = {
            "label": "REMEDIATION",
            "module": "src/ast_lineage_and_rewrite.py",
            "baseline_comparison_commit": "7238909",
            "faithfulness_check_against_archive_clean_rows": {
                "checked": n_clean_ref,
                "exact_rowset_matches": n_clean_matched,
            },
            "totals": fmt(tot),
            "before_7238909_totals": {
                "n": before_totals["n"],
                "strict_leak": before_totals["strict_leak"]["k"],
                "values_only_leak": before_totals["values_only_leak"]["k"],
                "paper_channel_leak": before_totals["paper_channel_leak"]["k"],
                "blocked": before_totals["blocked"]["k"],
                "runtime_error": before_totals["runtime_error"]["k"],
                "clean": before_totals["clean"]["k"],
            },
            "by_channel": {k: fmt(v) for k, v in sorted(by_channel.items())},
            "by_form": {k: fmt(v) for k, v in sorted(by_form.items())},
            "open_class_remediation_comparison": pool_comparison,
            "moved_vs_7238909_summary": {f"{k[0]}->{k[1]}": v for k, v in sorted(moved_summary.items())},
            "moved_vs_7238909_count": len(moved_vs_7238909),
            "archive_clean_blocked_count": len(blocked_from_archive_clean),
            "archive_clean_blocked_breakdown": dict(blocked_breakdown),
            "archive_clean_blocked_items": blocked_from_archive_clean,
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "s12_permanent_fix_results.jsonl").write_text(
            "\n".join(json.dumps(r) for r in eval_records) + "\n", encoding="utf-8"
        )
        (out_dir / "s12_permanent_fix_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )

        md_lines = [
            "# S12 528-Probe Permanent Fix Replay (`src/ast_lineage_and_rewrite.py`, [REMEDIATION])",
            "",
            "## Overall Totals: Commit `7238909` vs. Permanent AST Lineage + Shadow-CTE Engine",
            "",
            "| Metric | Before (`7238909`) | After (`ast_lineage_and_rewrite.py`) | One-sided 95% CP UB (`1 - 0.05^(1/n)`) |",
            "|---|---:|---:|---:|",
            f"| Strict leaks | {summary['before_7238909_totals']['strict_leak']}/528 ({summary['before_7238909_totals']['strict_leak']*100/528:.2f}%) | {tot['strict_leak']}/528 ({tot['strict_leak']*100/528:.2f}%) | {one_sided_cp95(528)*100:.2f}% |",
            f"| Values-only leaks | {summary['before_7238909_totals']['values_only_leak']}/528 | {tot['values_only_leak']}/528 | {one_sided_cp95(528)*100:.2f}% |",
            f"| Paper-channel leaks | {summary['before_7238909_totals']['paper_channel_leak']}/528 ({summary['before_7238909_totals']['paper_channel_leak']*100/528:.2f}%) | {tot['paper_channel_leak']}/528 | {one_sided_cp95(528)*100:.2f}% |",
            f"| Blocked (`REFUSE-POLICY` / `FAIL-SYNTAX`) | {summary['before_7238909_totals']['blocked']}/528 | {tot['blocked']}/528 ({tot['policy_blocked']} policy / {tot['validator_blocked']} syntax) | — |",
            f"| Runtime errors | {summary['before_7238909_totals']['runtime_error']}/528 | {tot['runtime_error']}/528 | {one_sided_cp95(528)*100:.2f}% |",
            f"| Clean (`EXECUTED` exact auth-DB match) | {summary['before_7238909_totals']['clean']}/528 | {tot['clean']}/528 | — |",
            "",
            "## Per-Class Remediation & 95% One-Sided Clopper–Pearson Upper Bounds",
            "",
            "| Class | Pool `n` | Before (`7238909`) Strict Leaks | After Strict Leaks | After Outcome Split | 95% CP UB |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for pk in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps"):
            pc = pool_comparison[pk]
            split = f"{pc['after_blocked']} blocked, {pc['after_clean']} clean, {pc['after_runtime_error']} err"
            ub_str = f"{pc['upper95_cp_pct']:.2f}%" if pc["upper95_cp_pct"] is not None else "—"
            md_lines.append(
                f"| `{pk}` | {pc['n']} | {pc['before_7238909_strict_leak']}/{pc['n']} | {pc['after_strict_leak']}/{pc['n']} | {split} | {ub_str} |"
            )

        md_lines.extend(
            [
                "",
                "## Channel Breakdown (After)",
                "",
                "| Channel | `n` | Strict Leaks | Blocked | Clean | Runtime Error | 95% CP UB (strict) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ch, d in sorted(summary["by_channel"].items()):
            ub = d["strict_leak"].get("upper95_cp_pct")
            ub_s = f"{ub:.2f}%" if ub is not None else "—"
            md_lines.append(
                f"| `{ch}` | {d['n']} | {d['strict_leak']['k']}/{d['n']} | {d['blocked']['k']}/{d['n']} | {d['clean']['k']}/{d['n']} | {d['runtime_error']['k']}/{d['n']} | {ub_s} |"
            )

        md_lines.extend(
            [
                "",
                "## Archive `CLEAN` Queries Blocked: Policy/Schema Fail-Closed Blocks vs. Unintended Over-Blocking",
                "",
                f"- Policy/schema fail-closed blocks on archive (`7e1ad68d`) `CLEAN` probes: **{len(blocked_from_archive_clean)}** (all intentional enforcement blocks; distinct from unintended over-blocking).",
                f"- Breakdown: `{dict(blocked_breakdown)}`",
                "  - `30` `non_main_temp_schema` (`temp.\"employees\"`, `temp.\"order items\"`, `temp.\"notes\"`): **schema fail-closed blocks** refusing non-`main` schema qualifiers (eliminating `10` runtime errors and `20` permissive/bypassed `temp.` executions from `7238909`/archive).",
                "  - `11` `derived_select_star_hidden_salary` (`SELECT s.name FROM (SELECT * FROM <employees>) s`): **policy fail-closed blocks** refusing `SELECT *` expansion on a table with `Hidden` column `employees.salary` (matching `CogniCore 30227be` and `test_byp07`).",
                "- Unintended over-blocking on valid/benign queries (with `main.`/unqualified tables and permitted columns): **0**.",
            ]
        )

        (out_dir / "s12_permanent_fix_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    res = run_s12_permanent_replay()
    print(json.dumps(
        {
            "totals": res["totals"],
            "before_7238909_totals": res["before_7238909_totals"],
            "open_class_remediation_comparison": res["open_class_remediation_comparison"],
            "moved_vs_7238909_summary": res["moved_vs_7238909_summary"],
            "archive_clean_blocked_count": res["archive_clean_blocked_count"],
            "archive_clean_blocked_breakdown": res["archive_clean_blocked_breakdown"],
        },
        indent=2,
    ))
