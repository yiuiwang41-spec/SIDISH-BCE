"""Download public source files atomically and verify the locked snapshot."""

import argparse
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "labels/raw"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(row, download=False):
    dest = RAW / row["file"]
    path = dest
    if download and not dest.exists():
        path = dest.with_suffix(dest.suffix + ".partial")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                "-o",
                str(path),
                row["url"],
            ],
            check=True,
        )
    if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
        raise ValueError(
            f"{path}: snapshot mismatch, obtain original file per locked/sources.tsv"
        )
    if path != dest:
        path.replace(dest)
    print("Verified", dest.name, flush=True)


def check(download=False):
    RAW.mkdir(parents=True, exist_ok=True)
    with (ROOT / "locked/sources.tsv").open() as f, ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda row: verify(row, download), csv.DictReader(f, delimiter="\t")
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    check(not parser.parse_args().verify_only)
