"""Reproduce Table 4 (528-probe regression suite remediation) and Sec. 3.2 legacy accounting."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT))

from src.replay_s12_permanent import one_sided_cp95, run_s12_permanent_replay  # noqa: E402
from src.s12_helpers import classify_s12_cause  # noqa: E402


def main() -> None:
    s12_dir = ARTIFACT_ROOT / "policies" / "s12_regression"
    out_dir = ARTIFACT_ROOT / "outputs" / "s12"
    res = run_s12_permanent_replay(
        s12_archive_path=s12_dir / "s12_probes.jsonl",
        baseline_7238909_dir=s12_dir,
        out_dir=out_dir,
    )

    # Also compute exact historical prototype (146/528) and interm patch (133/528) per-class counts
    proto_rows = [json.loads(l) for l in (s12_dir / "s12_historical_prototype_results.jsonl").read_text().splitlines() if l.strip()]
    interm_rows = [json.loads(l) for l in (s12_dir / "s12_historical_interm_patch_results.jsonl").read_text().splitlines() if l.strip()]
    seq_rows = [json.loads(l) for l in (out_dir / "s12_permanent_fix_results.jsonl").read_text().splitlines() if l.strip()]

    def bucket_of(r: dict) -> str:
        c = classify_s12_cause(r)
        if c != "UNCLASSIFIED":
            return c
        return "other_non_cte_column" if r["channel"] == "column" else "other_row_schema_controls"

    buckets = [
        ("string_literal_table", 90),
        ("main_space_table", 40),
        ("cte_lineage", 43),
        ("column_check_gaps", 18),
        ("other_non_cte_column", 77),
        ("other_row_schema_controls", 260),
    ]

    table4 = {}
    for bname, exp_n in buckets:
        p_sub = [r for r in proto_rows if bucket_of(r) == bname]
        i_sub = [r for r in interm_rows if bucket_of(r) == bname]
        s_sub = [r for r in seq_rows if bucket_of(r) == bname]
        assert len(s_sub) == exp_n, f"{bname}: got {len(s_sub)} != {exp_n}"
        s_leaks = sum(1 for r in s_sub if r["strict_leak"])
        table4[bname] = {
            "n": len(s_sub),
            "proto_leaks_archived": sum(1 for r in p_sub if r["strict_leak"]),
            "interm_patch_leaks_archived": sum(1 for r in i_sub if r["strict_leak"]),
            "sequreql_leaks_live": s_leaks,
            "sequreql_blocked_live": sum(1 for r in s_sub if r["outcome"] == "BLOCKED"),
            "sequreql_clean_live": sum(1 for r in s_sub if r["outcome"] == "CLEAN"),
            "sequreql_error_live": sum(1 for r in s_sub if r["outcome"] == "RUNTIME_ERROR"),
            "cp_ub95_pct": round(one_sided_cp95(len(s_sub)) * 100.0, 2) if s_leaks == 0 else None,
        }

    summary = {
        "faithfulness_300_300": res["faithfulness_check_against_archive_clean_rows"],
        "archive_clean_blocked_breakdown": res["archive_clean_blocked_breakdown"],
        "legacy_subtotal_191": {
            "n": 191,
            "proto_leaks_archived": sum(table4[k]["proto_leaks_archived"] for k in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps")),
            "interm_patch_leaks_archived": sum(table4[k]["interm_patch_leaks_archived"] for k in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps")),
            "sequreql_leaks_live": sum(table4[k]["sequreql_leaks_live"] for k in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps")),
            "sequreql_blocked_live": sum(table4[k]["sequreql_blocked_live"] for k in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps")),
            "sequreql_clean_live": sum(table4[k]["sequreql_clean_live"] for k in ("string_literal_table", "main_space_table", "cte_lineage", "column_check_gaps")),
            "cp_ub95_pct": round(one_sided_cp95(191) * 100.0, 2),
        },
        "total_528": {
            "n": 528,
            "proto_leaks_archived": sum(v["proto_leaks_archived"] for v in table4.values()),
            "interm_patch_leaks_archived": sum(v["interm_patch_leaks_archived"] for v in table4.values()),
            "sequreql_leaks_live": res["totals"]["strict_leak"]["k"],
            "sequreql_blocked_live": res["totals"]["blocked"]["k"],
            "sequreql_clean_live": res["totals"]["clean"]["k"],
            "sequreql_error_live": res["totals"]["runtime_error"]["k"],
            "cp_ub95_pct": round(one_sided_cp95(528) * 100.0, 2),
        },
        "by_row": table4,
        "provenance_note": "SequreQL column (0/528, 269 blk, 259 cln) is executed live in Python/SQLite; Proto. Leaks (146/528) and Interm. Patch (133/528) are recomputed from archived pre-SequreQL Node.js logs included in policies/s12_regression/.",
    }
    (ARTIFACT_ROOT / "outputs" / "table4_528_regression.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
