"""Download and verify Spider 1.0 (tables.json, dev.json, database/*.sqlite) inside external/spider_data/."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent
SPIDER_GDRIVE_URL = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&confirm=t"
SPIDER_CHECKSUMS = ARTIFACT_ROOT / "checksums" / "spider_checksums.sha256"


def _parse_checksums(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(None, 1)
        out.append((expected_hash.strip(), rel_path.strip()))
    return out


def verify_spider_checksums(root: Path = ARTIFACT_ROOT) -> bool:
    checks = _parse_checksums(SPIDER_CHECKSUMS)
    failures = 0
    for expected, rel in checks:
        p = root / rel
        if not p.is_file():
            print(f"MISSING: {rel}")
            failures += 1
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            print(f"MISMATCH: {rel} got={actual} expected={expected}")
            failures += 1
    if failures:
        return False
    print(f"Verified {len(checks)}/{len(checks)} Spider 1.0 files against checksums/spider_checksums.sha256.")
    return True


def _extract_spider_zip(zip_path: Path, out_parent: Path) -> None:
    wanted_exact = {
        "spider_data/tables.json",
        "spider_data/dev.json",
        "spider_data/README.txt",
    }
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if name in wanted_exact or name.startswith("spider_data/database/"):
                # Prevent path traversal
                rel = Path(name)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe zip entry: {name}")
                target = out_parent / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Spider 1.0 into external/spider_data/ and verify SHA-256 checksums.")
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional pre-downloaded Spider zip path")
    parser.add_argument("--url", type=str, default=SPIDER_GDRIVE_URL)
    args = parser.parse_args()

    out_parent = ARTIFACT_ROOT / "external" / "spider_data"
    if (out_parent / "spider_data" / "tables.json").is_file() and (out_parent / "spider_data" / "database").is_dir():
        if verify_spider_checksums(ARTIFACT_ROOT):
            print("Spider 1.0 already present and verified.")
            return

    out_parent.mkdir(parents=True, exist_ok=True)
    if args.zip_path is not None:
        print(f"Extracting Spider 1.0 from {args.zip_path} -> {out_parent}...")
        _extract_spider_zip(args.zip_path, out_parent)
    else:
        with tempfile.TemporaryDirectory(prefix="spider_dl_") as tmp_s:
            tmp_zip = Path(tmp_s) / "spider_data.zip"
            print(f"Downloading Spider 1.0 from {args.url} ...")
            req = urllib.request.Request(args.url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp_zip.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            print(f"Downloaded {tmp_zip.stat().st_size:,} bytes; extracting dev DBs & metadata...")
            _extract_spider_zip(tmp_zip, out_parent)

    if not verify_spider_checksums(ARTIFACT_ROOT):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
