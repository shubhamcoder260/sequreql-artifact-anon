#!/usr/bin/env bash
set -euo pipefail

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ARTIFACT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/11] Verifying bundled SHA-256 checksums..."
"${PYTHON_BIN}" scripts/verify_checksums.py --skip-spider

echo "[2/11] Ensuring Spider 1.0 dataset is present & checksum-verified inside external/spider_data/..."
"${PYTHON_BIN}" scripts/setup_spider_data.py

echo "[3/11] Verifying all bundled + Spider SHA-256 checksums..."
"${PYTHON_BIN}" scripts/verify_checksums.py

echo "[4/11] Regenerating dev_prompts.jsonl from template & checking prompt SHA-256..."
"${PYTHON_BIN}" generation/generate_prompts.py

echo "[5/11] Building Rowid-Hash and FK-Coherent K=8 SQLite overlays (Sec. 5.1)..."
"${PYTHON_BIN}" scripts/build_overlays.py

echo "[6/11] Running Sec. 3.1 & Table 1 (tab:drift_causes) baseline drift audit, root causes, and 40/68 sheets..."
"${PYTHON_BIN}" scripts/repro_sec3_audit_and_upstream.py

echo "[7/11] Verifying Table 2 (tab:authorizer) rules and upstream pcc-sql drift bugs..."
"${PYTHON_BIN}" scripts/repro_table1_authorizer.py
"${PYTHON_BIN}" scripts/repro_upstream_pccsql_bugs.py

echo "[8/11] Running Table 3 (tab:spider_four_arm: Four-arm evaluation across both overlays & models)..."
"${PYTHON_BIN}" scripts/repro_table2_four_arm.py

echo "[9/11] Running Table 4 (tab:compliant_613: 613-item policy-compliant subset across both overlays & models)..."
"${PYTHON_BIN}" scripts/repro_table3_compliant_613.py

echo "[10/11] Running Sec. 5.2 latency check, legacy/supplemental 528-probe suite, and Table 5 (tab:refusal_taxonomy)..."
"${PYTHON_BIN}" scripts/repro_sec5_latency.py --mode both
"${PYTHON_BIN}" scripts/repro_table4_528_regression.py
"${PYTHON_BIN}" scripts/repro_table6_refusal_taxonomy.py

echo "[11/11] Running Sec. 5.4 pytest suites (146/146, 176/176, 17/17)..."
"${PYTHON_BIN}" scripts/repro_table5_test_suites.py

echo "ALL_REPRODUCTION_CHECKS_COMPLETED"
