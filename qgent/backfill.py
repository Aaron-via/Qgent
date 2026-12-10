from __future__ import annotations

import hashlib
from pathlib import Path

from .config import Settings, get_settings
from .db import Database
from .ingest import PdfNotFound, resolve_pdf, set_paper_sha
from .logging import configure, log


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backfill_hashes(db: Database, settings: Settings) -> tuple[int, int]:
    """Fill `papers.pdf_sha256` for rows imported before the column existed.

    The upload endpoint deduplicates by hash. Legacy rows have NULL, so the
    first re-upload of one of those papers would be stored as a "(2)" copy and
    parsed before the title check catches it. One pass over the existing PDFs
    closes that gap.
    """
    with db.read() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT p.id, u.storage_prefix FROM papers p"
            " JOIN users u ON u.id = p.user_id"
            " WHERE p.pdf_sha256 IS NULL ORDER BY p.id"
        )
        papers = [(int(row[0]), str(row[1] or "")) for row in cur.fetchall()]

    done = 0
    skipped = 0
    for paper_id, prefix in papers:
        try:
            path = resolve_pdf(settings, db, paper_id, None, prefix)
        except PdfNotFound as exc:
            log().warning("paper %s: %s", paper_id, exc)
            skipped += 1
            continue
        set_paper_sha(db, paper_id, _sha256(path))
        done += 1
    return done, skipped


def main() -> int:
    settings = get_settings()
    configure(settings.log_level, settings.log_json)
    db = Database(
        settings.database_url, minconn=1, maxconn=max(2, settings.db_pool_min)
    )
    try:
        done, skipped = backfill_hashes(db, settings)
    finally:
        db.close()
    print(f"backfilled {done} paper(s), skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
