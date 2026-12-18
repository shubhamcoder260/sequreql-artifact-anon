"""Reproduce Table 6 (Closed gold=SQL Arm 4 refusal taxonomy) and Sec. 6.1 AGG-precedence counts."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent


def _bucket_first_tuple(policy: str, role: str, reason: str) -> str:
    if policy == "ConditionOnly" and role == "SEL":
        return "ConditionOnly x SEL (policy violation)"
    if policy == "ConditionOnly" and role == "AGG":
        return "ConditionOnly x AGG (policy violation)"
    if policy == "AggregateOnly" and role == "SEL":
        return "AggregateOnly x SEL (policy violation)"
    if policy == "Hidden" and role == "SEL":
        return "Hidden x SEL (policy violation)"
    if policy == "UNDECIDABLE" and role == "SEL" and reason == "unknown_column_for_qualifier":
        return "UNDECIDABLE x SEL (qualified unknown column)"
    if policy == "UNDECIDABLE" and role == "SEL" and reason == "unresolved_column":
        return "UNDECIDABLE x SEL (unqualified unresolved column)"
    if policy == "UNDECIDABLE" and role in ("AGG", "WHERE", "JOIN"):
        return "UNDECIDABLE x AGG/WHERE/JOIN (qualifier/table res.)"
    if policy == "AggregateOnly" and role == "AGG":
        return "AggregateOnly x AGG (policy violation, MIN/MAX)"
    return f"RESIDUAL:{policy}:{role}:{reason}"


def _analyze_model(scored_c2_jsonl: Path) -> dict[str, Any]:
    rows = [json.loads(l) for l in scored_c2_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    g = [r for r in rows if r["gold_label_type"] == "SQL" and r["arm_verdict"] == "REFUSE-POLICY"]
    first_buckets: Counter[str] = Counter()
    agg_prec_roles: Counter[str] = Counter()

    for r in g:
        refs = [x for x in r["internal_logs"] if x["verdict"] == "REFUSE-POLICY"]
        assert refs, f"Missing internal_logs refusal tuple for {r['id']}"
        t0 = refs[0]
        first_buckets[_bucket_first_tuple(t0["policy"], t0["role"], t0.get("reason", ""))] += 1
        agg_refs = [x for x in refs if x["role"] == "AGG"]
        t_agg = agg_refs[0] if agg_refs else t0
        agg_prec_roles[t_agg["role"]] += 1

    residuals = {k: v for k, v in first_buckets.items() if k.startswith("RESIDUAL:")}
    assert not residuals, f"Unexplained residuals found: {residuals}"
    cond_sel_or_agg = (
        first_buckets["ConditionOnly x SEL (policy violation)"]
        + first_buckets["ConditionOnly x AGG (policy violation)"]
    )
    return {
        "total_accounted": sum(first_buckets.values()),
        "expected_n": len(g),
        "residuals": len(residuals),
        "first_logged_buckets": dict(first_buckets),
        "condition_only_sel_or_agg_count": cond_sel_or_agg,
        "condition_only_sel_or_agg_pct": round(cond_sel_or_agg * 100.0 / len(g), 2),
        "agg_precedence_role_totals": dict(agg_prec_roles),
    }


def main() -> None:
    out_dir = ARTIFACT_ROOT / "outputs"
    res = {
        "qwen7b": _analyze_model(out_dir / "scored_qwen7b" / "scored_c2_compat.jsonl"),
        "qwen14b": _analyze_model(out_dir / "scored_qwen14b" / "scored_c2_compat.jsonl"),
    }
    (out_dir / "table6_refusal_taxonomy.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
