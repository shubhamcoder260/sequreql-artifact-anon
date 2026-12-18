"""Test 2: Read-only SQLite SQLITE_READ physical-access logger over 532 (7B) and 521 (14B) Arm 4 queries."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
for p in (
    str(ARTIFACT_ROOT / "upstream_pcc_sql"),
    str(ARTIFACT_ROOT / "audit_engine"),
    str(ARTIFACT_ROOT),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.prompt import load_schemas_raw  # noqa: E402
from src.ast_lineage_and_rewrite import _readonly_sqlite_authorizer  # noqa: E402
from src.sequreql_governor import govern_and_execute  # noqa: E402
from src.step2_tier_a_overlay import tenant_for_query_idx  # noqa: E402

OUT_DIR = ARTIFACT_ROOT / "outputs" / "sqlite_read"


def ub95_zero(n: int) -> float:
    return round((1.0 - (0.05 ** (1.0 / n))) * 100.0, 2) if n > 0 else 0.0


def run_sqlite_read_logger(
    model_tag: str,
    ov_name: str,
    db_dir: Path,
    schemas: dict,
    dev_by_id: dict,
    idx_by_id: dict[str, int],
) -> dict[str, Any]:
    c2_path = ARTIFACT_ROOT / "outputs" / f"scored_{model_tag}" / "scored_c2_compat.jsonl"
    c2_rows = [json.loads(l) for l in c2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    exec_rows = [r for r in c2_rows if r["arm_verdict"] == "PASS"]

    n_exec = 0
    non_main_reads = 0
    sqlite_catalog_reads = 0
    tenant_reads_total = 0
    hidden_non_tenant_reads = 0
    per_item_logs = []

    for r in exec_rows:
        qid = r["id"]
        db_id = r["db_id"]
        tau = tenant_for_query_idx(idx_by_id[qid])
        db_path = db_dir / db_id / f"{db_id}.sqlite"
        pols = dev_by_id[qid]["column_policies"]

        dec = govern_and_execute(
            r["candidate_sql"] or r["final_sql"],
            pols,
            schemas[db_id],
            tenant_id=tau,
            db_path=db_path,
            dqs_mode="spider_literal_rhs",
            repair_fn=None,
            enforce_column_gate=True,
            enforce_shadow=True,
            execute_on_sqlite=False,
        )
        assert dec.verdict == "PASS" and dec.injected_sql, f"Unexpected Arm 4 failure on {qid}: {dec.verdict}"

        touched: list[dict[str, str | None]] = []

        def logging_authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
            rc = _readonly_sqlite_authorizer(action, arg1, arg2, db_name, source)
            if action == sqlite3.SQLITE_READ:
                touched.append({"table": arg1, "column": arg2, "db_name": db_name, "auth_rc": str(rc)})
            return rc

        con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        con.execute("PRAGMA query_only = ON")
        con.set_authorizer(logging_authorizer)
        cur = con.cursor()
        cur.execute(dec.injected_sql)
        cur.fetchall()
        con.close()

        n_exec += 1
        for t in touched:
            tbl = (t["table"] or "").lower()
            col = (t["column"] or "").lower()
            dbn = (t["db_name"] or "").lower() if t["db_name"] is not None else None
            if tbl.startswith("sqlite_"):
                sqlite_catalog_reads += 1
            if dbn is not None and dbn != "main":
                non_main_reads += 1
            if col == "__tenant":
                tenant_reads_total += 1
            elif t["table"] and t["column"]:
                # Check policy of physical column touched
                full_key = f"{t['table']}.{t['column']}"
                if pols.get(full_key, "Public") == "Hidden":
                    hidden_non_tenant_reads += 1

        per_item_logs.append({
            "id": qid,
            "db_id": db_id,
            "tau": tau,
            "n_sqlite_reads": len(touched),
            "physical_cols_touched": sorted({f"{t['table']}.{t['column']}" for t in touched if t["table"] and t["column"]}),
        })

    (OUT_DIR / f"sqlite_read_log_{ov_name}_{model_tag}.jsonl").write_text(
        "\n".join(json.dumps(x) for x in per_item_logs) + "\n", encoding="utf-8"
    )
    return {
        "n_executed": n_exec,
        "non_main_reads": non_main_reads,
        "non_main_reads_ub95_pct": ub95_zero(n_exec) if non_main_reads == 0 else None,
        "sqlite_catalog_reads": sqlite_catalog_reads,
        "sqlite_catalog_reads_ub95_pct": ub95_zero(n_exec) if sqlite_catalog_reads == 0 else None,
        "hidden_non_tenant_reads": hidden_non_tenant_reads,
        "hidden_non_tenant_ub95_pct": ub95_zero(n_exec) if hidden_non_tenant_reads == 0 else None,
        "shadow_cte_tenant_col_reads": tenant_reads_total,
        "note": "SQLITE_READ logs physical (table, column) accesses in main; it cannot distinguish SEL/WHERE/AGG roles.",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spider_dir = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data"
    schemas = load_schemas_raw(spider_dir / "tables.json")
    dev_list = json.loads((ARTIFACT_ROOT / "upstream_pcc_sql" / "data" / "dev.json").read_text(encoding="utf-8"))
    dev_by_id = {str(r["id"]): r for r in dev_list}
    idx_by_id = {str(r["id"]): i for i, r in enumerate(dev_list)}

    summary = {}
    for ov_name, db_sub in (("tier_a_rowid_hash", "tier_a_dbs"), ("tier_b_fk_coherent", "tier_b_fk_dbs")):
        db_dir = ARTIFACT_ROOT / "workdir" / db_sub
        summary[ov_name] = {
            "qwen7b": run_sqlite_read_logger("qwen7b", ov_name, db_dir, schemas, dev_by_id, idx_by_id),
            "qwen14b": run_sqlite_read_logger("qwen14b", ov_name, db_dir, schemas, dev_by_id, idx_by_id),
        }

    (OUT_DIR / "sqlite_read_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
