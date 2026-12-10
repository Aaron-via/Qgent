#!/usr/bin/env python3
"""Audit every paper against the report the pipeline wrote for it.

Two independent counts, compared:

  * what the database actually holds, computed here by calling the pipeline's
    own selection functions (`build_table_units` / `build_text_blocks` /
    `build_equation_blocks`) and subtracting the stored evidence paths;
  * what `papers.extraction_report` claims, written by the last import or
    audit.

They should agree.  Where they do not, the report is wrong -- either it claims
a unit that is present ("over-reported"), or, worse, a unit is missing and the
report never mentioned it ("silent"), which is the failure this whole
mechanism exists to prevent.  A paper with no report at all was imported before
the column existed: its losses are real but unrecorded, and `--audit-db` fills
them in without spending an API call.

One class is deliberately outside this comparison: a table the report calls
stored-in-part has rows, and this script only sees absence.  Its entries are
listed separately rather than counted as contradictions -- the report is the
only thing that can see them, and `--resume` is the only thing that can settle
them.

Read-only: `connect_readonly`, SELECTs only.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

import chat_agent as ca
import extract_pipeline as ep

ROOT = Path(__file__).resolve().parent
PARSED_DIR = ROOT / "parsed"
TREE_NAME = "content_tree.json"

NON_WORD_RE = re.compile(r"[^0-9a-z一-鿿]+")


def normalise(value: str) -> str:
    return NON_WORD_RE.sub("", value.lower())


def db_paths(conn, table: str, column: str, paper_id: int, jsonb: bool) -> set[str]:
    """The evidence paths this paper already has rows for in `table`.

    `jsonb` selects the extraction: `experiments.evidence_path` and
    `claims.evidence_path` are JSONB holding a plain JSON string, while
    `text_chunks.evidence_path` is TEXT -- the same value, two types, so the
    caller has to say which one it is asking about.
    """
    expr = f"{column} #>> '{{}}'" if jsonb else column
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT DISTINCT {expr} FROM {table} WHERE paper_id = %s",
            (paper_id,),
        )
        return {row[0] for row in cur.fetchall() if row[0]}


def units_for(tree: dict) -> tuple[list, list, list]:
    """The units an import of this tree would prepare, tables first."""
    stats = ep.TextStats()
    tables = ep.build_table_units(tree)
    text = ep.build_text_blocks(tree, ep.DEFAULT_MIN_TEXT_CHARS, False, stats)
    equations = ep.build_equation_blocks(tree, False, stats)
    return tables, text, equations


def main() -> int:
    dsn = os.getenv("DATABASE_URL", ca.DEFAULT_DSN)
    conn = ca.connect_readonly(dsn)
    totals = Counter()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, title, status, extraction_report FROM papers ORDER BY id")
            papers = cur.fetchall()
        by_title = {normalise(row[1] or ""): row for row in papers}

        for tree_path in sorted(PARSED_DIR.glob(f"*/{TREE_NAME}")):
            stem = tree_path.parent.name
            tree = json.loads(tree_path.read_text(encoding="utf-8"))
            row = by_title.get(normalise(tree.get("title") or stem))
            if row is None:
                print(f"{stem:<18} not in database -- skipping")
                continue
            paper_id, title, status, report = row
            tables, text, equations = units_for(tree)
            have_exp = db_paths(conn, "experiments", "evidence_path", paper_id, jsonb=True)
            have_txt = db_paths(conn, "text_chunks", "evidence_path", paper_id, jsonb=False)

            # A table with no rows is only a loss when the pipeline's own test
            # says so: `check_table_rows` counts the rows the table prints and
            # exempts theory tables (O(n^2) complexity, checklists), which have
            # no measurable value to store.  Counting bare absence here would
            # report every sample dump as a gap and bury the real ones.
            #
            # A run that reached the model has already asked about each table,
            # and its "nothing measurable in it" verdict is recorded in the
            # report -- reading rows here can only disagree with it.
            read_empty = set((report or {}).get("tables_read_empty") or [])
            missing: set[tuple[str, str]] = set()
            empty_by_nature = 0
            unverifiable = 0
            for unit in tables:
                if unit.evidence_path in have_exp:
                    continue
                if unit.evidence_path in read_empty:
                    empty_by_nature += 1
                    continue
                check = ep.check_table_rows(unit, 0)
                if check["warned"]:
                    missing.add(("table", unit.evidence_path))
                elif check.get("reason"):
                    empty_by_nature += 1
                else:
                    unverifiable += 1
            missing |= {
                ("text", block.evidence_path)
                for block in [*text, *equations]
                if block.evidence_path not in have_txt
            }
            claimed = {
                (entry.get("kind"), entry.get("evidence_path"))
                for entry in (report or {}).get("lost", [])
            }
            # A table the report calls half-stored has rows, so it is not in
            # `missing` -- absence is the only thing this script can see.  That
            # is not a contradiction, it is the class only the report knows
            # about, so it is reported apart instead of as an over-report.
            partial = {
                (kind, path)
                for kind, path in claimed - missing
                if kind == "table" and path in have_exp
            }
            claimed_here = claimed - partial

            silent = missing - claimed_here
            over = claimed_here - missing
            print(f"\n[{paper_id}] {title[:60]}")
            print(
                f"  status={status:<8} report={'none (pre-fix)' if report is None else str(report.get('lost_total')) + ' lost'}"
                f"   actual missing: table={sum(1 for k, _ in missing if k == 'table')}"
                f" text={sum(1 for k, _ in missing if k == 'text')}"
                f" (of {len(tables)} tables, {len(text)} blocks, {len(equations)} equations;"
                f" {empty_by_nature} table(s) empty by nature, {unverifiable} unverifiable)"
            )
            if partial:
                print(
                    f"  {len(partial)} table(s) recorded as stored only in part -- "
                    "has rows, so only a re-read can judge it:"
                )
                for kind, path in sorted(partial)[:5]:
                    print(f"    {kind:<5} {path}")
            if silent:
                print(f"  SILENT {len(silent)} unit(s) -- missing and not in the report:")
                for kind, path in sorted(silent)[:5]:
                    print(f"    {kind:<5} {path}")
            if over:
                print(f"  over-reported {len(over)} unit(s) -- in the report but present now:")
                for kind, path in sorted(over)[:5]:
                    print(f"    {kind:<5} {path}")
            if not silent and not over and report is not None:
                print("  cross-check: the report matches the rows")
            totals["papers"] += 1
            totals["silent"] += len(silent)
            totals["over"] += len(over)
            totals["partial"] += len(partial)
            totals["unreported"] += report is None and bool(missing)
    finally:
        conn.close()

    print("\n" + "=" * 70)
    print(
        f"papers audited: {totals['papers']} | silent losses (report is wrong): "
        f"{totals['silent']} | over-reported: {totals['over']} | recorded as "
        f"stored-in-part (not judgeable here): {totals['partial']} | papers with "
        f"rows missing and no report at all: {totals['unreported']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
