"""Reproduce Table 5 and Sec. 5.4 pytest counts (146/146 8 focused suites, 176/176 full local tests, 17/17 audit_engine tests)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent

EIGHT_FOCUSED_SUITES = [
    ("seg_01_string_literal_table", "tests/test_seg_01_string_literal_table.py", 18),
    ("seg_02_main_space_tenant", "tests/test_seg_02_main_space_tenant.py", 16),
    ("seg_03_cte_lineage_repairs", "tests/test_seg_03_cte_lineage_repairs.py", 12),
    ("seg_04_set_ops_and_windows", "tests/test_seg_04_set_ops_and_windows.py", 17),
    ("seg_05_joins_subqueries_dialect", "tests/test_seg_05_joins_subqueries_dialect.py", 20),
    ("seg_06_sandbox_and_imports", "tests/test_seg_06_sandbox_and_imports.py", 28),
    ("seg_07_benign_utility_vs_blocks", "tests/test_seg_07_benign_utility_vs_blocks.py", 13),
    ("deep_cross_feature_analysis", "tests/test_deep_cross_feature_analysis.py", 22),
]


def _run_pytest(targets: list[str], extra_pythonpath: list[str]) -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(extra_pythonpath)
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *targets]
    proc = subprocess.run(cmd, cwd=str(ARTIFACT_ROOT), env=env, capture_output=True, text=True)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    summary_line = out.splitlines()[-1] if out.splitlines() else ""
    m_pass = re.search(r"(\d+)\s+passed", summary_line)
    m_fail = re.search(r"(\d+)\s+failed", summary_line)
    m_skip = re.search(r"(\d+)\s+skipped", summary_line)
    return {
        "returncode": proc.returncode,
        "passed": int(m_pass.group(1)) if m_pass else 0,
        "failed": int(m_fail.group(1)) if m_fail else 0,
        "skipped": int(m_skip.group(1)) if m_skip else 0,
        "summary_line": summary_line,
    }


def main() -> None:
    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_rows = []
    for label, rel, exp_n in EIGHT_FOCUSED_SUITES:
        res = _run_pytest([rel], [str(ARTIFACT_ROOT)])
        res["name"] = label
        res["file"] = rel
        res["expected_passed"] = exp_n
        suite_rows.append(res)

    focused_all = _run_pytest([rel for _, rel, _ in EIGHT_FOCUSED_SUITES], [str(ARTIFACT_ROOT)])
    full_local = _run_pytest(["tests"], [str(ARTIFACT_ROOT)])
    audit_c1_c2 = _run_pytest(
        ["audit_engine/c1_audit/test_c1_role_resolver.py", "audit_engine/c2_audit/test_c2_gate.py"],
        [str(ARTIFACT_ROOT / "audit_engine"), str(ARTIFACT_ROOT / "upstream_pcc_sql")],
    )

    payload = {
        "eight_focused_suites_individual": suite_rows,
        "eight_focused_suites_total": focused_all,
        "full_local_13_suites": full_local,
        "audit_engine_c1_c2": audit_c1_c2,
    }
    (out_dir / "table5_test_suites.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if (
        focused_all["passed"] != 146 or focused_all["failed"] != 0
        or full_local["passed"] != 176 or full_local["failed"] != 0
        or audit_c1_c2["passed"] != 17 or audit_c1_c2["failed"] != 0
    ):
        raise SystemExit("Pytest suite counts did not match expected 146/176/17!")


if __name__ == "__main__":
    main()
