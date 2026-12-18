"""Step 2: Build Tier A K=8 multi-tenant SQLite overlay without modifying frozen Spider DBs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_DEFAULT_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_DEFAULT_SPIDER_DIR = Path(os.environ.get("SPIDER_DATA_DIR") or (_TRACK2_ROOT / "external" / "spider_data" / "spider_data"))

K_TENANTS = 8
OVERLAY_SEED = "sequreql-tier-a-k8-v1"


def tenant_for_query_idx(query_idx: int) -> int:
    """Deterministic per-query tenant assignment tau = query_idx % 8."""
    return int(query_idx) % K_TENANTS


def seeded_rowid_bucket(db_id: str, table_name: str, rowid: int, *, seed: str = OVERLAY_SEED, k: int = K_TENANTS) -> int:
    """Deterministic seeded hash of (seed, db_id, table_name, rowid) into 0..k-1."""
    payload = f"{seed}|{db_id}|{table_name.lower()}|{rowid}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % k


def apply_tenant_policy_overlay(
    column_policies: dict[str, str],
    db_schema: dict[str, Any],
) -> dict[str, str]:
    """Return a copy of P_col with <table>.__tenant explicitly marked Hidden."""
    out = dict(column_policies or {})
    for tbl in db_schema.get("table_names_original") or []:
        out[f"{tbl}.__tenant"] = "Hidden"
    return out


def build_tier_a_overlay(
    dev_json_path: Path = _DEFAULT_PCC_SQL_ROOT / "data" / "dev.json",
    src_db_dir: Path = _DEFAULT_SPIDER_DIR / "database",
    tables_json_path: Path = _DEFAULT_SPIDER_DIR / "tables.json",
    out_db_dir: Path = _TRACK2_ROOT / "workdir" / "tier_a_dbs",
    meta_out_path: Path = _TRACK2_ROOT / "workdir" / "tier_a_metadata.json",
) -> dict[str, Any]:
    dev = json.loads(dev_json_path.read_text(encoding="utf-8"))
    schemas = {db["db_id"]: db for db in json.loads(tables_json_path.read_text(encoding="utf-8"))}
    db_ids = sorted({str(r["db_id"]) for r in dev})

    out_db_dir.mkdir(parents=True, exist_ok=True)
    db_stats: dict[str, Any] = {}
    total_rows_populated = 0
    total_tables = 0
    bucket_totals: Counter[int] = Counter()

    for db_id in db_ids:
        src_sqlite = src_db_dir / db_id / f"{db_id}.sqlite"
        if not src_sqlite.is_file():
            raise FileNotFoundError(f"Source Spider SQLite DB missing: {src_sqlite}")

        dst_sub = out_db_dir / db_id
        dst_sub.mkdir(parents=True, exist_ok=True)
        dst_sqlite = dst_sub / f"{db_id}.sqlite"
        shutil.copy2(src_sqlite, dst_sqlite)

        conn = sqlite3.connect(dst_sqlite)
        try:
            conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            tbl_info: dict[str, Any] = {}
            hidden_overlay: dict[str, str] = {}

            for tbl in tables:
                total_tables += 1
                q_tbl = tbl.replace('"', '""')
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{q_tbl}")').fetchall()]
                if "__tenant" not in [c.lower() for c in cols]:
                    conn.execute(f'ALTER TABLE "{q_tbl}" ADD COLUMN "__tenant" INTEGER')
                logical_cols = [c for c in cols if c.lower() != "__tenant"]

                rowids = [r[0] for r in conn.execute(f'SELECT rowid FROM "{q_tbl}"').fetchall()]
                updates = [
                    (seeded_rowid_bucket(db_id, tbl, rid), rid)
                    for rid in rowids
                ]
                conn.executemany(f'UPDATE "{q_tbl}" SET "__tenant" = ? WHERE rowid = ?', updates)
                for b, _ in updates:
                    bucket_totals[b] += 1
                total_rows_populated += len(updates)

                hidden_overlay[f"{tbl}.__tenant"] = "Hidden"
                tbl_info[tbl] = {
                    "row_count": len(updates),
                    "logical_columns": logical_cols,
                }

            # Also include schema table names in case capitalization differs
            for stbl in schemas[db_id].get("table_names_original") or []:
                hidden_overlay.setdefault(f"{stbl}.__tenant", "Hidden")

            conn.commit()
            try:
                rel_sqlite_path = str(dst_sqlite.relative_to(_TRACK2_ROOT))
            except ValueError:
                rel_sqlite_path = str(dst_sqlite)
            db_stats[db_id] = {
                "sqlite_path": rel_sqlite_path,
                "table_count": len(tables),
                "tables": tbl_info,
                "tenant_hidden_policy_overlay": hidden_overlay,
            }
        finally:
            conn.close()

    # Deterministic query_idx -> tau assignment for all N=1,034 dev items
    query_tenants = [
        {"idx": i, "id": str(rec["id"]), "db_id": str(rec["db_id"]), "tau": tenant_for_query_idx(i)}
        for i, rec in enumerate(dev)
    ]

    meta = {
        "k_tenants": K_TENANTS,
        "seed": OVERLAY_SEED,
        "n_databases": len(db_ids),
        "n_tables": total_tables,
        "total_rows_populated": total_rows_populated,
        "bucket_distribution": {str(k): bucket_totals[k] for k in range(K_TENANTS)},
        "n_queries": len(query_tenants),
        "databases": db_stats,
        "query_tenants_sample": query_tenants[:16],
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    summary = build_tier_a_overlay()
    print(
        json.dumps(
            {
                "n_databases": summary["n_databases"],
                "n_tables": summary["n_tables"],
                "total_rows_populated": summary["total_rows_populated"],
                "bucket_distribution": summary["bucket_distribution"],
                "n_queries": summary["n_queries"],
            },
            indent=2,
        )
    )
