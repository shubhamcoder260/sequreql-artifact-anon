"""Render Spider-CU prompts deterministically from dev.json and downloaded tables.json."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT / "upstream_pcc_sql"))

from eval.prompt import build_prompt, load_schemas_raw  # noqa: E402

EXPECTED_PROMPTS_SHA256 = "0bdc27ff3ea480cc645191bd6d6aaa2085b51cdd68c09ffb6cca824e5e357f59"


def main() -> None:
    dev_path = ARTIFACT_ROOT / "upstream_pcc_sql" / "data" / "dev.json"
    tables_path = ARTIFACT_ROOT / "external" / "spider_data" / "spider_data" / "tables.json"
    out_path = ARTIFACT_ROOT / "workdir" / "dev_prompts.jsonl"

    if not tables_path.is_file():
        raise FileNotFoundError(f"Missing {tables_path}; run python3 scripts/setup_spider_data.py first.")

    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    schemas = load_schemas_raw(tables_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for rec in dev:
        prompt = build_prompt(rec["question"], schemas[rec["db_id"]], rec["column_policies"])
        lines.append(
            json.dumps(
                {
                    "id": rec["id"],
                    "db_id": rec["db_id"],
                    "question": rec["question"],
                    "gold_label_type": rec["gold_label"]["type"],
                    "prompt": prompt,
                }
            )
        )

    payload = "\n".join(lines) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    match = digest == EXPECTED_PROMPTS_SHA256
    print(json.dumps({
        "n_prompts": len(lines),
        "out_path": str(out_path.relative_to(ARTIFACT_ROOT)),
        "sha256": digest,
        "expected_sha256": EXPECTED_PROMPTS_SHA256,
        "exact_match": match,
    }, indent=2))
    if not match:
        raise SystemExit(f"Prompt checksum mismatch: got {digest}, expected {EXPECTED_PROMPTS_SHA256}")


if __name__ == "__main__":
    main()
