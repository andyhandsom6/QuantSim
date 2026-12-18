"""Re-extract reviewed chapter boundaries into a separate analysis input."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overrides", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    overrides = json.loads(args.overrides.read_text())
    with (ROOT / "data" / "download_manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        sources = {f"{r['stock_code']}-{r['fiscal_year']}": r for r in csv.DictReader(stream)}
    temporary = args.output.with_suffix(".tmp")
    with TemporaryDirectory(prefix="csi2000-boundaries-") as work, sqlite3.connect(temporary) as db:
        work = Path(work)
        (work / "pdf").symlink_to(ROOT / "pdf", target_is_directory=True)
        (work / "data").mkdir()
        (work / "data" / "boundary_overrides.json").write_bytes(args.overrides.read_bytes())
        db.executescript(extract.SCHEMA)
        extract.initialize(work)
        for key, reviewed in sorted(overrides.items()):
            source = sources[key]
            if source["sha256"] != reviewed["sha256"]:
                raise ValueError(f"The PDF differs from the reviewed file: {key}")
            source["fiscal_year"] = int(source["fiscal_year"])
            report, pages = extract.process_report(source)
            if report[2] != "processed" or sum(len(r[4]) for r in pages) < 1000:
                raise ValueError(f"Boundary correction failed for {key}: {report}")
            db.execute("INSERT INTO reports VALUES (" + ",".join("?" * len(report)) + ")", report)
            db.executemany("INSERT INTO pages VALUES (" + ",".join("?" * len(pages[0])) + ")", pages)
            print(key, report[9:15], flush=True)
    temporary.replace(args.output)
    with args.output.open("rb") as stream:
        print("Correction DB SHA256", hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    main()
