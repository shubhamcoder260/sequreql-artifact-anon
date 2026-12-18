"""Phase 2 Step B2: Build FK-coherent K=8 tenant overlay and report orphan and ambiguous rows."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_TRACK2_ROOT = Path(os.environ.get("SEQUREQL_TRACK2_ROOT") or Path(__file__).resolve().parent.parent)
_DEFAULT_PCC_SQL_ROOT = Path(os.environ.get("PCC_SQL_ROOT") or (_TRACK2_ROOT / "upstream_pcc_sql"))
_DEFAULT_SPIDER_DIR = Path(os.environ.get("SPIDER_DATA_DIR") or (_TRACK2_ROOT / "external" / "spider_data" / "spider_data"))

K_TENANTS = 8
OVERLAY_SEED = "sequreql-tier-a-k8-v1"


def seeded_rowid_bucket(
    db_id: str,
    table_name: str,
    rowid: int,
    *,
    seed: str = OVERLAY_SEED,
    k: int = K_TENANTS,
) -> int:
    payload = f"{seed}|{db_id}|{table_name.lower()}|{rowid}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % k


def build_fk_coherent_overlay(
    dev_json_path: Path = _DEFAULT_PCC_SQL_ROOT / "data" / "dev.json",
    src_db_dir: Path = _DEFAULT_SPIDER_DIR / "database",
    tables_json_path: Path = _DEFAULT_SPIDER_DIR / "tables.json",
    out_db_dir: Path = _TRACK2_ROOT / "workdir" / "tier_b_fk_dbs",
    report_json_path: Path = _TRACK2_ROOT / "outputs" / "b2_fk_overlay_report.json",
    report_md_path: Path = _TRACK2_ROOT / "outputs" / "b2_fk_overlay_report.md",
) -> dict[str, Any]:
    dev = json.loads(dev_json_path.read_text(encoding="utf-8"))
    schemas = {db["db_id"]: db for db in json.loads(tables_json_path.read_text(encoding="utf-8"))}
    db_ids = sorted({str(r["db_id"]) for r in dev})

    out_db_dir.mkdir(parents=True, exist_ok=True)
    report_json_path.parent.mkdir(parents=True, exist_ok=True)

    totals: Counter[str] = Counter()
    bucket_totals: Counter[int] = Counter()
    db_reports: dict[str, Any] = {}

    for db_id in db_ids:
        src_sqlite = src_db_dir / db_id / f"{db_id}.sqlite"
        dst_sub = out_db_dir / db_id
        dst_sub.mkdir(parents=True, exist_ok=True)
        dst_sqlite = dst_sub / f"{db_id}.sqlite"
        shutil.copy2(src_sqlite, dst_sqlite)

        conn = sqlite3.connect(dst_sqlite)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        try:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            t_map = {t.lower(): t for t in tables}

            # Compare SQLite PRAGMA foreign_key_list with Spider tables.json foreign_keys
            fks_by_tbl: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
            for tbl in tables:
                seen_edges: set[tuple[str, str, str, str]] = set()
                q_tbl = tbl.replace('"', '""')
                for fk in conn.execute(f'PRAGMA foreign_key_list("{q_tbl}")').fetchall():
                    pt = t_map[fk[2].lower()]
                    edge = (tbl, fk[3], pt, fk[4])
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        fks_by_tbl[tbl].append((fk[3], pt, fk[4]))

            # Topological order (parent roots first)
            ordered: list[str] = []
            done: set[str] = set()
            while len(ordered) < len(tables):
                progressed = False
                for tbl in tables:
                    if tbl in done:
                        continue
                    parents = {pt for _, pt, _ in fks_by_tbl[tbl] if pt != tbl}
                    if parents <= done:
                        ordered.append(tbl)
                        done.add(tbl)
                        progressed = True
                if not progressed:
                    ordered.extend(t for t in tables if t not in done)
                    break

            tenants_by_tbl: dict[str, dict[int, int]] = {}
            db_counts: Counter[str] = Counter()
            tbl_details: dict[str, Any] = {}

            for tbl in ordered:
                q_tbl = tbl.replace('"', '""')
                cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{q_tbl}")').fetchall()]
                if "__tenant" not in [c.lower() for c in cols]:
                    conn.execute(f'ALTER TABLE "{q_tbl}" ADD COLUMN "__tenant" INTEGER')
                col_idx = {c.lower(): i + 1 for i, c in enumerate(cols)}
                tbl_rows = conn.execute(f'SELECT rowid, * FROM "{q_tbl}"').fetchall()
                fks = fks_by_tbl[tbl]

                t_assign: dict[int, int] = {}
                t_stat: Counter[str] = Counter()
                updates: list[tuple[int, int]] = []

                if not fks:
                    for row in tbl_rows:
                        rid = int(row[0])
                        tau = seeded_rowid_bucket(db_id, tbl, rid)
                        t_assign[rid] = tau
                        updates.append((tau, rid))
                        t_stat["root"] += 1
                else:
                    # Fast indexed lookup preserving SQLite column type affinity via TEMP table
                    per_row_cands: dict[int, set[int]] = {int(row[0]): set() for row in tbl_rows}
                    per_row_orphan: set[int] = set()
                    per_row_nonnull: set[int] = set()

                    for fk_idx, (cc, pt, pc) in enumerate(fks):
                        q_pt = pt.replace('"', '""')
                        pt_info = conn.execute(f'PRAGMA table_info("{q_pt}")').fetchall()
                        pc_type = next((r[2] for r in pt_info if r[1].lower() == pc.lower()), "")
                        col_decl = f"k {pc_type}" if pc_type else "k"
                        conn.execute("DROP TABLE IF EXISTS temp._p_idx")
                        conn.execute(f"CREATE TEMP TABLE _p_idx ({col_decl}, tau INTEGER)")
                        q_pc = pc.replace('"', '""')
                        conn.execute(
                            f'INSERT INTO temp._p_idx (k, tau) SELECT "{q_pc}", "__tenant" FROM "{q_pt}" WHERE "{q_pc}" IS NOT NULL'
                        )
                        conn.execute("CREATE INDEX temp._p_idx_k ON _p_idx(k)")
                        q_cc = cc.replace('"', '""')
                        joined = conn.execute(
                            f'SELECT c.rowid, c."{q_cc}", p.tau FROM "{q_tbl}" c LEFT JOIN temp._p_idx p ON c."{q_cc}" = p.k'
                        ).fetchall()
                        for rid_raw, fk_val, p_tau in joined:
                            rid = int(rid_raw)
                            if fk_val is None:
                                continue
                            per_row_nonnull.add(rid)
                            if p_tau is None:
                                per_row_orphan.add(rid)
                            else:
                                per_row_cands[rid].add(int(p_tau))
                        conn.execute("DROP TABLE IF EXISTS temp._p_idx")

                    for row in tbl_rows:
                        rid = int(row[0])
                        cand = per_row_cands[rid]
                        has_orphan = rid in per_row_orphan
                        has_non_null = rid in per_row_nonnull
                        if has_orphan and len(cand) == 0:
                            tau = seeded_rowid_bucket(db_id, tbl, rid)
                            t_stat["orphan_no_parent"] += 1
                        elif has_orphan:
                            tau = (
                                next(iter(cand))
                                if len(cand) == 1
                                else seeded_rowid_bucket(db_id, tbl, rid)
                            )
                            t_stat["orphan_partial"] += 1
                        elif not has_non_null:
                            tau = seeded_rowid_bucket(db_id, tbl, rid)
                            t_stat["null_fk"] += 1
                        elif len(cand) == 1:
                            tau = next(iter(cand))
                            t_stat["coherent_child"] += 1
                        else:
                            tau = seeded_rowid_bucket(db_id, tbl, rid)
                            t_stat["ambiguous_multi_parent"] += 1

                        t_assign[rid] = tau
                        updates.append((tau, rid))

                conn.executemany(f'UPDATE "{q_tbl}" SET "__tenant" = ? WHERE rowid = ?', updates)
                for tau, _ in updates:
                    bucket_totals[tau] += 1
                tenants_by_tbl[tbl] = t_assign
                db_counts += t_stat
                tbl_details[tbl] = {
                    "row_count": len(tbl_rows),
                    "fks": [f"{cc} -> {pt}.{pc}" for cc, pt, pc in fks],
                    "breakdown": dict(t_stat),
                }

            conn.commit()
            totals += db_counts
            db_reports[db_id] = {
                "sqlite_path": str(dst_sqlite.relative_to(_TRACK2_ROOT)),
                "totals": dict(db_counts),
                "total_rows": sum(db_counts.values()),
                "tables": tbl_details,
            }
        finally:
            conn.close()

    summary = {
        "k_tenants": K_TENANTS,
        "seed": OVERLAY_SEED,
        "fallback_policy": {
            "orphan_no_parent": "seeded SHA-256 bucket mod 8",
            "orphan_partial": "unique valid parent tenant if len(cand)==1 else seeded SHA-256 bucket mod 8",
            "null_fk": "seeded SHA-256 bucket mod 8",
            "ambiguous_multi_parent": "seeded SHA-256 bucket mod 8",
        },
        "n_databases": len(db_ids),
        "total_rows": sum(totals.values()),
        "totals": dict(totals),
        "bucket_distribution": {str(k): bucket_totals[k] for k in range(K_TENANTS)},
        "databases": db_reports,
    }
    report_json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# FK-Coherent Multi-Tenant Overlay Report (`Tier B`)",
        "",
        f"- **Databases:** `{len(db_ids)}` Spider-CU SQLite databases | **Total rows:** `{sum(totals.values()):,}` | **Tenants:** `K = {K_TENANTS}` (`0..7`)",
        f"- **Root rows (0 outgoing FKs):** `{totals['root']:,}`",
        f"- **FK-coherent child rows (unique agreed parent tenant):** `{totals['coherent_child']:,}`",
        f"- **Orphan rows:** `{totals['orphan_no_parent'] + totals['orphan_partial']:,}` (`orphan_no_parent = {totals['orphan_no_parent']:,}`, `orphan_partial = {totals['orphan_partial']:,}`)",
        f"- **Ambiguous rows (conflicting multi-parent tenants):** `{totals['ambiguous_multi_parent']:,}`",
        f"- **All-NULL FK child rows:** `{totals['null_fk']:,}`",
        "",
        "| Database | Total Rows | Root | Coherent Child | Orphan (No Parent / Partial) | Ambiguous Multi-Parent |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for db_id in db_ids:
        t = db_reports[db_id]["totals"]
        md.append(
            f"| `{db_id}` | {db_reports[db_id]['total_rows']:,} | {t.get('root', 0):,} | "
            f"{t.get('coherent_child', 0):,} | {t.get('orphan_no_parent', 0):,} / {t.get('orphan_partial', 0):,} | "
            f"{t.get('ambiguous_multi_parent', 0):,} |"
        )
    report_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = build_fk_coherent_overlay()
    print(json.dumps({k: v for k, v in res.items() if k != "databases"}, indent=2))
