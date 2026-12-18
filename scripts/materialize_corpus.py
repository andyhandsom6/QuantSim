"""Apply the reviewed MD&A pages to a downloadable SQLite snapshot."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def materialize(source, corrections, output):
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix(".tmp")
    temporary.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
            with closing(sqlite3.connect(temporary, uri=True)) as db:
                original.backup(db)
                db.execute("ATTACH DATABASE ? AS corrected", (corrections.resolve().as_uri() + "?mode=ro",))
                changes = db.execute("SELECT stock_code, fiscal_year FROM corrected.reports").fetchall()
                with db:
                    for key in changes:
                        old = db.execute("SELECT pdf_sha256, source_url FROM reports WHERE stock_code=? AND fiscal_year=?", key).fetchone()
                        reviewed = db.execute(
                            "SELECT pdf_sha256, source_url FROM corrected.reports WHERE stock_code=? AND fiscal_year=? AND status='processed'",
                            key,
                        ).fetchone()
                        if not old or old != reviewed:
                            raise ValueError(f"Source PDF mismatch for {key}")
                        db.execute("DELETE FROM pages WHERE stock_code=? AND fiscal_year=?", key)
                        db.execute("DELETE FROM reports WHERE stock_code=? AND fiscal_year=?", key)
                        db.execute("INSERT INTO reports SELECT * FROM corrected.reports WHERE stock_code=? AND fiscal_year=?", key)
                        db.execute("INSERT INTO pages SELECT * FROM corrected.pages WHERE stock_code=? AND fiscal_year=?", key)
                if db.execute("PRAGMA integrity_check").fetchone() != ("ok",) or db.execute("PRAGMA foreign_key_check").fetchall():
                    raise ValueError("Database integrity check failed")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "corrections", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    materialize(args.source, args.corrections, args.output)
