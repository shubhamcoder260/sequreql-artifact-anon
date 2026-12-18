"""Build Tier-A Rowid-Hash and Tier-B FK-Coherent K=8 SQLite overlays and verify Sec. 5.1 counts."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT))

from src.phase2_fk_overlay import build_fk_coherent_overlay  # noqa: E402
from src.step2_tier_a_overlay import build_tier_a_overlay, tenant_for_query_idx  # noqa: E402


def main() -> None:
    pcc_dev_path = ARTIFACT_ROOT / "upstream_pcc_sql" / "data" / "dev.json"
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = json.loads(pcc_dev_path.read_text(encoding="utf-8"))
    taus_all = Counter(tenant_for_query_idx(i) for i in range(len(dev)))
    taus_gold_sql = Counter(tenant_for_query_idx(i) for i, r in enumerate(dev) if r["gold_label"]["type"] == "SQL")

    tier_a = build_tier_a_overlay(
        dev_json_path=pcc_dev_path,
        src_db_dir=spider_dir / "database",
        tables_json_path=spider_dir / "tables.json",
        out_db_dir=ARTIFACT_ROOT / "workdir" / "tier_a_dbs",
        meta_out_path=ARTIFACT_ROOT / "workdir" / "tier_a_metadata.json",
    )
    tier_b = build_fk_coherent_overlay(
        dev_json_path=pcc_dev_path,
        src_db_dir=spider_dir / "database",
        tables_json_path=spider_dir / "tables.json",
        out_db_dir=ARTIFACT_ROOT / "workdir" / "tier_b_fk_dbs",
        report_json_path=out_dir / "b2_fk_overlay_report.json",
        report_md_path=out_dir / "b2_fk_overlay_report.md",
    )

    orphan_by_db = {
        db_id: {
            "orphan_no_parent": info["totals"].get("orphan_no_parent", 0),
            "orphan_partial": info["totals"].get("orphan_partial", 0),
        }
        for db_id, info in tier_b["databases"].items()
        if info["totals"].get("orphan_no_parent", 0) or info["totals"].get("orphan_partial", 0)
    }

    summary = {
        "n_databases": tier_a["n_databases"],
        "tier_a_total_rows": tier_a["total_rows_populated"],
        "tier_b_total_rows": tier_b["total_rows"],
        "taus_all_min_max": [min(taus_all.values()), max(taus_all.values())],
        "taus_gold_sql_min_max": [min(taus_gold_sql.values()), max(taus_gold_sql.values())],
        "taus_all_counts": dict(sorted(taus_all.items())),
        "taus_gold_sql_counts": dict(sorted(taus_gold_sql.items())),
        "tier_b_totals": tier_b["totals"],
        "tier_b_orphan_total": tier_b["totals"].get("orphan_no_parent", 0) + tier_b["totals"].get("orphan_partial", 0),
        "tier_b_orphan_by_db": orphan_by_db,
        "tier_b_null_fk_rows": tier_b["totals"].get("null_fk", 0),
    }
    (out_dir / "sec5_1_overlay_counts.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
