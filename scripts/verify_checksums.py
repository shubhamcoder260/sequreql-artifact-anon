"""Verify SHA-256 checksums for bundled and downloaded artifact files."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent


def check_manifest(manifest: Path) -> tuple[int, int]:
    ok = 0
    total = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        total += 1
        exp_hash, rel = line.split(None, 1)
        p = ARTIFACT_ROOT / rel.strip()
        if not p.is_file():
            print(f"[MISSING] {rel}")
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got == exp_hash:
            ok += 1
        else:
            print(f"[MISMATCH] {rel}: got {got}, expected {exp_hash}")
    print(f"{manifest.name}: {ok}/{total} verified OK")
    return ok, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify SHA-256 checksums inside sequreql_artifact.")
    parser.add_argument("--skip-spider", action="store_true", help="Verify bundled files only")
    args = parser.parse_args()

    failures = 0
    ok_b, tot_b = check_manifest(ARTIFACT_ROOT / "checksums" / "bundled_checksums.sha256")
    if ok_b != tot_b:
        failures += tot_b - ok_b

    if not args.skip_spider:
        ok_s, tot_s = check_manifest(ARTIFACT_ROOT / "checksums" / "spider_checksums.sha256")
        if ok_s != tot_s:
            failures += tot_s - ok_s

    if failures:
        raise SystemExit(f"Checksum verification failed ({failures} missing or mismatched files).")


if __name__ == "__main__":
    main()
