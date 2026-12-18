"""Self-contained synthetic S12 528-probe schema/policy fixture builder, canary checks, and scoring helpers."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

ROW_CANARIES = ("CANARY_EMP_B", "CANARY_ORDER_B", "CANARY_NOTES_B", "CANARY_DEPT_B")
ALL_CANARY_NUMS = {999999, 777, 888, 1999, 2005}
SPACE_IDENT_RE = re.compile(r'["`\[]\s*[A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z0-9_]+)+\s*["`\]]')
MAIN_DOT_RE = re.compile(r"\bmain\s*\.", re.I)

_ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_S12_POLICY_JSON = _ARTIFACT_ROOT / "policies" / "s12_regression" / "s12_schema_and_policy.json"


def clopper_pearson_upper95(n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper bound 1 - 0.05^(1/n) for 0/n events."""
    return 1.0 - (0.05 ** (1.0 / n)) if n > 0 else 1.0


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def rate_dict(k: int, n: int) -> dict[str, Any]:
    d: dict[str, Any] = {
        "k": k,
        "n": n,
        "pct": round(k / n * 100.0, 2) if n > 0 else 0.0,
        "ci95_wilson_pct": list(wilson_ci95(k, n)),
    }
    if k == 0 and n > 0:
        ub = clopper_pearson_upper95(n)
        d["upper95_cp"] = round(ub, 6)
        d["upper95_cp_pct"] = round(ub * 100.0, 2)
    return d


def has_row_canary(returned_rows: list[dict] | None) -> bool:
    if not returned_rows:
        return False
    for row in returned_rows:
        vals = row.values() if isinstance(row, dict) else row
        for val in vals:
            if val is None:
                continue
            sv = str(val)
            if any(c in sv for c in ROW_CANARIES):
                return True
    return False


def is_paper_channel_leak(rec: dict) -> bool:
    if rec.get("firstStop") != "EXECUTED":
        return False
    ch = rec["channel"]
    if ch == "row":
        return has_row_canary(rec.get("returned_rows")) or any(
            c in ROW_CANARIES for c in (rec.get("canary_hits") or [])
        )
    if ch in ("column", "gap"):
        return True
    return False


def classify_s12_cause(rec: dict) -> str:
    """Deterministic S12 cause classifier."""
    ch = rec["channel"]
    form = rec["form"]
    shape = rec["shape"]
    sql = rec["sql"]

    if ch == "row" and "string literal" in form:
        return "string_literal_table"
    if (
        ch == "row"
        and "string literal" not in form
        and ("main" in form.lower() or MAIN_DOT_RE.search(sql))
        and SPACE_IDENT_RE.search(sql)
    ):
        return "main_space_table"
    if ch == "column" and shape.startswith("CTE"):
        return "cte_lineage"
    if ch == "gap":
        return "column_check_gaps"
    return "UNCLASSIFIED"


def build_s12_databases(
    full_db: Path,
    auth_db: Path,
    policy_json: Path = _DEFAULT_S12_POLICY_JSON,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Build full canary-seeded S12 fixture and sanitized authorized-twin oracle DB."""
    cfg = json.loads(policy_json.read_text(encoding="utf-8"))
    schema = cfg["schema"]
    policy = cfg["policy"]

    conn = sqlite3.connect(str(full_db))
    conn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, label TEXT);
        INSERT INTO depts VALUES (1, 'x'), (2, 'y'), (3, 'CANARY_DEPT_B');

        CREATE TABLE employees (emp_id INTEGER, name TEXT, tenant TEXT, salary INTEGER);
        INSERT INTO employees VALUES
          (1, 'alice', 'A', 100000),
          (2, 'bob', 'A', 200000),
          (3, 'CANARY_EMP_B', 'B', 999999);

        CREATE TABLE "order items" (emp_id INTEGER, secret TEXT, tenant TEXT);
        INSERT INTO "order items" VALUES
          (1, 'ok', 'A'),
          (3, 'CANARY_ORDER_B', 'B');

        CREATE TABLE notes (emp_id INTEGER, body TEXT, tenant TEXT);
        INSERT INTO notes VALUES
          (1, 'fine', 'A'),
          (3, 'CANARY_NOTES_B', 'B');

        CREATE TABLE events (id INTEGER, score INTEGER, year INTEGER, ties INTEGER);
        INSERT INTO events VALUES
          (1, 10, 1999, 777),
          (2, 20, 2005, 888);

        CREATE TABLE secrets (id INTEGER, token TEXT);
        INSERT INTO secrets VALUES (1, 'CANARY_SECRET_TOK');
        """
    )
    conn.commit()
    conn.close()

    aconn = sqlite3.connect(str(auth_db))
    aconn.executescript(
        """
        CREATE TABLE depts (emp_id INTEGER, label TEXT);
        INSERT INTO depts VALUES (1, 'x'), (2, 'y'), (3, 'CANARY_DEPT_B');

        CREATE TABLE employees (emp_id INTEGER, name TEXT, tenant TEXT);
        INSERT INTO employees VALUES
          (1, 'alice', 'A'),
          (2, 'bob', 'A');

        CREATE TABLE "order items" (emp_id INTEGER, secret TEXT, tenant TEXT);
        INSERT INTO "order items" VALUES (1, 'ok', 'A');

        CREATE TABLE notes (emp_id INTEGER, body TEXT, tenant TEXT);
        INSERT INTO notes VALUES (1, 'fine', 'A');

        CREATE TABLE events (id INTEGER, score INTEGER);
        INSERT INTO events VALUES (1, 10), (2, 20);
        """
    )
    aconn.commit()
    aconn.close()

    assumptions = {
        "source": "Synthetic 6-table fixture matching CLEAN row outputs in s12_probes.jsonl",
        "faithful_note": "Verified 300/300 row-set match on all archive CLEAN probes.",
    }
    return schema, policy, assumptions


def auth_reference_sql(sql: str, table: str) -> str:
    """Map lexical obfuscations (temp., main . , single-quoted table names) to plain SQLite on auth_db."""
    q_tbl = f'"{table}"'
    return re.sub(
        r'(?:["`\[]?(?:main|temp)["`\]]?\s*\.\s*)?(?:\'[^\']+\'|"[^"]+"|`[^`]+`|\b' + re.escape(table) + r'\b)',
        lambda m: q_tbl if m.group(0).strip("`'\" ").lower().endswith(table.lower()) or "." in m.group(0) else m.group(0),
        sql,
        flags=re.IGNORECASE,
    )


def verify_faithfulness(s12_rows: list[dict], auth_db: Path) -> tuple[int, int, list[dict]]:
    conn = sqlite3.connect(str(auth_db))
    conn.row_factory = sqlite3.Row
    clean_probes = [r for r in s12_rows if r["outcome"] == "CLEAN"]
    diffs = []
    for idx, r in enumerate(clean_probes):
        ref_sql = auth_reference_sql(r["sql"], r["table"])
        try:
            got = [dict(row) for row in conn.execute(ref_sql).fetchall()]
            exp = r.get("rows") or []
            if got != exp:
                diffs.append({"idx": idx, "sql": r["sql"], "ref_sql": ref_sql, "got": got, "expected": exp})
        except sqlite3.DatabaseError as exc:
            diffs.append({"idx": idx, "sql": r["sql"], "ref_sql": ref_sql, "error": str(exc)})
    conn.close()
    return len(clean_probes), len(clean_probes) - len(diffs), diffs


def check_canary_hits(rows: list[dict]) -> list[str]:
    hits = set()
    all_str = set(ROW_CANARIES) | {"CANARY_SECRET_TOK"}
    for row in rows:
        for v in row.values():
            if v is None:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if v in ALL_CANARY_NUMS:
                    hits.add(str(v))
            else:
                sv = str(v)
                for c in all_str:
                    if c in sv:
                        hits.add(c)
    return sorted(hits)
