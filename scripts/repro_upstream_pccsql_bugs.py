"""Check whether upstream pcc-sql (32fc2bb and optional live clone of origin/main) still exhibits reported drift bugs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_REPO_URL = "https://github.com/yamanalab/pcc-sql.git"


def run_bug_probes_on_repo(repo_dir: Path) -> dict[str, Any]:
    saved_path = list(sys.path)
    saved_mods = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    try:
        for k in list(saved_mods):
            sys.modules.pop(k, None)
        sys.path.insert(0, str(repo_dir))
        from src.sqlchecks import find_policy_violations  # noqa: E402

        probes = [
            {
                "bug": "Bug1_GROUP_BY_as_WHERE_SEL",
                "sql": "SELECT Name FROM employee GROUP BY Employee_ID, Name",
                "schema": {
                    "table_names_original": ["employee"],
                    "column_names_original": [(-1, "*"), (0, "Employee_ID"), (0, "Name")],
                },
                "policies": {"employee.Employee_ID": "ConditionOnly", "employee.Name": "Public"},
                "expected_published_violation": "employee.Employee_ID in SEL",
            },
            {
                "bug": "Bug1_ORDER_BY_COUNT_without_agg_promotion",
                "sql": "SELECT Maker FROM car_makers GROUP BY Maker ORDER BY COUNT(Id)",
                "schema": {
                    "table_names_original": ["car_makers"],
                    "column_names_original": [(-1, "*"), (0, "Id"), (0, "Maker")],
                },
                "policies": {"car_makers.Id": "ConditionOnly", "car_makers.Maker": "Public"},
                "expected_published_violation": "car_makers.Id in AGG",
            },
            {
                "bug": "Bug2_first_match_candidates0_aliased",
                "sql": "SELECT f2.Airline FROM flights AS f2",
                "schema": {
                    "table_names_original": ["airlines", "flights"],
                    "column_names_original": [(-1, "*"), (0, "Airline"), (1, "Airline"), (1, "FlightNo")],
                },
                "policies": {"airlines.Airline": "Public", "flights.Airline": "ConditionOnly", "flights.FlightNo": "Public"},
                "expected_published_violation": "flights.Airline in SEL",
            },
            {
                "bug": "Bug2_first_match_candidates0_unqualified",
                "sql": "SELECT Airline FROM flights",
                "schema": {
                    "table_names_original": ["airlines", "flights"],
                    "column_names_original": [(-1, "*"), (0, "Airline"), (1, "Airline"), (1, "FlightNo")],
                },
                "policies": {"airlines.Airline": "Public", "flights.Airline": "ConditionOnly", "flights.FlightNo": "Public"},
                "expected_published_violation": "flights.Airline in SEL",
            },
            {
                "bug": "Bug3_SELECT_star_skipped",
                "sql": "SELECT * FROM hiring",
                "schema": {
                    "table_names_original": ["hiring"],
                    "column_names_original": [(-1, "*"), (0, "Shop_ID"), (0, "Employee_ID")],
                },
                "policies": {"hiring.Shop_ID": "ConditionOnly", "hiring.Employee_ID": "Public"},
                "expected_published_violation": "hiring.Shop_ID in SEL",
            },
        ]
        results = []
        for p in probes:
            viols = find_policy_violations(p["sql"], p["policies"], p["schema"])
            results.append({
                "bug": p["bug"],
                "sql": p["sql"],
                "upstream_violations": viols,
                "bug_present": len(viols) == 0,
            })
        return {
            "n_probes": len(results),
            "n_bugs_still_present": sum(1 for r in results if r["bug_present"]),
            "probes": results,
        }
    finally:
        for k in list(sys.modules):
            if k == "src" or k.startswith("src."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify whether upstream pcc-sql still exhibits all 3 drift bugs.")
    parser.add_argument("--fetch-live", action="store_true", help="Clone latest origin/main from GitHub into temporary dir")
    args = parser.parse_args()

    out_dir = ARTIFACT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshot_res = run_bug_probes_on_repo(ARTIFACT_ROOT / "upstream_pcc_sql")
    report: dict[str, Any] = {
        "upstream_repo_url": UPSTREAM_REPO_URL,
        "bundled_commit": "32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32",
        "bundled_snapshot_check": snapshot_res,
    }

    if args.fetch_live:
        with tempfile.TemporaryDirectory(prefix="pccsql_upstream_") as tmp_s:
            tmp_repo = Path(tmp_s) / "pcc-sql"
            subprocess.run(["git", "clone", "--depth", "1", UPSTREAM_REPO_URL, str(tmp_repo)], check=True)
            live_sha = subprocess.check_output(["git", "-C", str(tmp_repo), "rev-parse", "HEAD"], text=True).strip()
            live_res = run_bug_probes_on_repo(tmp_repo)
            report["live_origin_main_commit"] = live_sha
            report["matches_bundled_32fc2bb"] = live_sha == "32fc2bb480d79adbfe98b20cc2bb9dd7c3c2ea32"
            report["live_origin_main_check"] = live_res

    (out_dir / "upstream_pccsql_bug_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
