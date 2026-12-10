"""Seed a minimal dataset for the Playwright suite.

The browser tests need one paper that has a PDF on disk and a matching parsed
tree; everything else (chat, task cards) is stubbed in the specs. Run this
before `npm run test:e2e` in CI:

    python scripts/seed_e2e.py

It applies migrations, generates a one-page PDF with pypdf, writes the parsed
tree, and inserts the paper row. Safe to run repeatedly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psycopg2  # noqa: E402
from pypdf import PdfWriter  # noqa: E402

from qgent.config import get_settings  # noqa: E402
from qgent.migrations import apply_migrations  # noqa: E402

TITLE = "Attention Is All You Need"
STEM = "1706.03762v7"


def main() -> int:
    settings = get_settings()
    apply_migrations(settings.database_url)

    pdf_path = settings.pdf_dir / f"{STEM}.pdf"
    tree_path = settings.parsed_dir / STEM / settings.tree_name
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    tree_path.parent.mkdir(parents=True, exist_ok=True)

    if not pdf_path.is_file():
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        with pdf_path.open("wb") as fh:
            writer.write(fh)

    if not tree_path.is_file():
        tree_path.write_text(
            json.dumps({"title": TITLE}, ensure_ascii=False),
            encoding="utf-8",
        )

    conn = psycopg2.connect(settings.database_url)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM papers"
                " WHERE user_id = 1 AND title = %s LIMIT 1",
                (TITLE,),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO papers (user_id, title, status)"
                    " VALUES (1, %s, 'done') RETURNING id",
                    (TITLE,),
                )
                paper_id = int(cur.fetchone()[0])
            else:
                paper_id = int(row[0])
    finally:
        conn.close()

    print(f"seeded paper {paper_id}: {TITLE} ({STEM}.pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())