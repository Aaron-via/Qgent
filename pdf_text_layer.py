#!/usr/bin/env python3
"""Recover table sub-values that MinerU merged into one cell, from the PDF text layer.

MinerU's layout model sometimes reads several printed rows into one table cell:
the three rows of Table 1 in "Understanding the Behaviour of Contrastive Loss"
become ``71.533.9170.093`` instead of ``71.53``, ``3.917`` and ``0.093``.  The
numbers are still separate in the PDF's text layer (no OCR, no vision model), so
the same page can be used to split the merged cell.

How it works:

  * scan the content tree for table cells that look like a concatenation of
    two or more decimal numbers (``79.753.860.04``);
  * for each such table, find the PDF page whose text contains the table's row
    labels (and, when available, the metric names printed on the rows);
  * split a cell only when exactly one split is made of numbers that occur on
    that page, so a coincidence from another page cannot rewrite a value; when
    the table itself prints accuracy/uniformity/tolerance, their fixed
    2-decimal / 0.x shape may break a token-level tie, but only when the parts
    also occur on the page;
  * replace the cell with the separated numbers, keeping the table shape and
    every block index (and therefore every evidence path) unchanged, and record
    the page and cell count on the block as ``pdf_text_layer``.

The table is the input to the extraction prompt; ``"71.53 3.917 0.093"`` plus
the adjacent ``accuracy uniformity tolerance`` cell lets the model emit one
record per metric.  The values stay numeric, so the row ledger still counts the
row as data.

No text layer (scanned PDF), no pypdf, an unmatched page or an ambiguous split
all leave the tree untouched.  The feature is local and cheap: the PDF is only
opened when at least one concatenated cell exists.

    # inspect an existing tree without changing it
    python pdf_text_layer.py --pdf pdfs/2012.09740v2.pdf \
        --tree parsed/2012.09740v2/content_tree.json

    # rewrite the tree in place
    python pdf_text_layer.py --pdf pdfs/2012.09740v2.pdf \
        --tree parsed/2012.09740v2/content_tree.json --write
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from table_rows import classify_table, header_texts, parse_table

# A printed number in the PDF text layer.  At least one decimal point keeps a
# bare "7" from becoming a split part.
NUM_RE = re.compile(r"\d+(?:\.\d+)+")
# A cell that may be several numbers concatenated: "79.753.860.04" has three
# decimal groups, a single printed value ("0.030") has one.
CONCAT_RE = re.compile(r"^\d+(?:\.\d+){2,}$")
METRIC_NAMES = ("accuracy", "uniformity", "tolerance")
# Fallback for the accuracy / uniformity / tolerance table shape: accuracy is
# printed with two decimals, tolerance starts at 0.  Only used when the table
# itself names those three metrics, never for unrelated numeric cells.
METRIC_PATTERN_RE = re.compile(r"^(\d+\.\d{2})(\d+\.\d+?)(0\.\d+)$")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def numeric_tokens(text: str) -> list[str]:
    """Every printed decimal number in a page of PDF text."""
    return NUM_RE.findall(text or "")


def split_concatenated(
    cell: str, token_set: set[str], expected: int | None = None
) -> list[str] | None:
    """Split ``79.753.860.04`` into parts that all occur on the page.

    Returns None whenever the split is not unique (or no split exists).  A
    merged cell is worth rewriting only when the PDF text layer leaves no
    choice about where each printed number ends.
    """
    cell = (cell or "").strip()
    if not CONCAT_RE.match(cell) or cell in token_set:
        return None

    def splits(count: int) -> set[tuple[str, ...]]:
        results: set[tuple[str, ...]] = set()

        def walk(position: int, left: int, parts: list[str]) -> None:
            if left == 1:
                tail = cell[position:]
                if tail in token_set:
                    results.add(tuple(parts + [tail]))
                return
            for end in range(position + 1, len(cell)):
                token = cell[position:end]
                if token in token_set:
                    walk(end, left - 1, parts + [token])

        walk(0, count, [])
        return results

    if expected and 2 <= expected <= 6:
        results = splits(expected)
        if len(results) == 1:
            return list(next(iter(results)))
        if results:
            # The hinted shape has more than one token-level reading; trying a
            # different part count would pick a shape the table did not print.
            return None
        counts = [count for count in (2, 3, 4, 5) if count != expected]
    else:
        counts = [2, 3, 4, 5]

    every_split: set[tuple[str, ...]] = set()
    for count in counts:
        every_split |= splits(count)
    if len(every_split) == 1:
        return list(next(iter(every_split)))
    return None


def split_by_metric_pattern(cell: str) -> list[str] | None:
    """Split the accuracy / uniformity / tolerance shape.

    This does not consult the page; the caller must confirm that the parts are
    printed on the table's page before using them.
    """
    match = METRIC_PATTERN_RE.fullmatch((cell or "").strip())
    return list(match.groups()) if match else None


def page_texts(pdf_path: Path) -> list[str]:
    """Text layer of every PDF page; raises if pypdf is unavailable."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # a scanned-PDF-only install may omit pypdf
        raise RuntimeError("pypdf is not installed") from exc
    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def _cells(content: str) -> list[str]:
    try:
        rows, _ = parse_table(content)
    except Exception:
        return []
    return [cell.text.strip() for row in rows for cell in row.cells]


def _candidates(content: str) -> list[str]:
    cells = _cells(content)
    return [cell for cell in dict.fromkeys(cells) if CONCAT_RE.match(cell)]


def _metric_names(cells: list[str]) -> list[str]:
    """The longest accuracy/uniformity/tolerance list printed in a cell."""
    best: list[str] = []
    for cell in cells:
        text = _norm(cell)
        present = [name for name in METRIC_NAMES if name in text]
        if len(present) > len(best):
            best = present
    return best


def _labels(ledger: Any) -> list[str]:
    """Short printed strings that identify the table inside the PDF.

    Only the table's own header and row labels are used.  Caption candidates
    are deliberately excluded: they may belong to the neighbouring table (the
    very failure this pipeline is built to handle), and using one to choose a
    page could point at the wrong page.
    """
    rows = ledger.rows
    width = max((sum(cell.colspan for cell in row.cells) for row in rows), default=0)
    labels: list[str] = []
    if ledger.header_rows and width:
        for text in header_texts(rows, ledger.header_rows, width):
            text = (text or "").strip()
            if (
                len(text) >= 3
                and re.search(r"[A-Za-z一-鿿]", text)
                and not NUM_RE.fullmatch(text)
            ):
                labels.append(text)
    for row in rows[ledger.header_rows :]:
        if not row.cells:
            continue
        first = row.cells[0].text.strip()
        if (
            first
            and len(first) >= 2
            and not NUM_RE.fullmatch(first)
            and not re.fullmatch(r"[\d.]+", first)
        ):
            labels.append(first)
    return list(dict.fromkeys(_norm(label) for label in labels if label.strip()))


def _find_page(
    pages: list[str], labels: list[str], metric_names: list[str]
) -> int | None:
    """Best page for a table: row labels first, metric row labels second."""
    best_index: int | None = None
    best_key: tuple[int, int, int] | None = None
    for index, text in enumerate(pages):
        ntext = _norm(text)
        label_hits = sum(1 for label in labels if label and label in ntext)
        metric_hits = sum(
            1
            for name in metric_names
            if re.search(rf"(?im)^\s*{re.escape(name)}\b", text)
        )
        # A page with neither the table's names nor its metric rows is not a
        # candidate; empty text (a scanned page) never matches.
        if label_hits == 0 and metric_hits < 2:
            continue
        key = (label_hits * 2 + metric_hits * 3, label_hits, metric_hits)
        if best_key is None or key > best_key:
            best_key, best_index = key, index
    return best_index


def enrich_tree(tree: dict[str, Any], pdf_path: Path) -> dict[str, Any]:
    """Split merged numeric cells in every table of the tree, in place.

    Returns a small report.  The tree is only modified for a table whose page
    was found and whose cells have an unambiguous split; all other blocks --
    including every block index and evidence path -- stay exactly as they were.
    """
    tables: list[tuple[dict[str, Any], int, dict[str, Any], list[str], list[str]]] = []
    for section in tree.get("sections") or []:
        for index, block in enumerate(section.get("blocks") or []):
            content = block.get("content") or ""
            if block.get("type") != "table" or not content:
                continue
            candidates = _candidates(content)
            if candidates:
                tables.append((section, index, block, _cells(content), candidates))
    if not tables:
        return {
            "enabled": True,
            "pages": 0,
            "tables": 0,
            "tables_recovered": 0,
            "recovered_cells": 0,
            "details": [],
        }

    pages = page_texts(pdf_path)
    details: list[dict[str, Any]] = []
    recovered_total = 0
    unmatched = 0
    for section, index, block, cells, candidates in tables:
        content = block.get("content") or ""
        ledger = classify_table(content)
        names = _metric_names(cells)
        expected = len(names) if 2 <= len(names) <= 6 else None
        labels = _labels(ledger)
        page = _find_page(pages, labels, names)
        if page is None:
            unmatched += 1
            continue
        token_set = set(numeric_tokens(pages[page]))
        pattern_ok = set(METRIC_NAMES) <= set(names)
        recovered = 0
        # Longest first: if one cell's digits are a prefix of another's, the
        # longer replacement cannot then be hit by the shorter string.
        for cell in sorted(candidates, key=len, reverse=True):
            parts = split_concatenated(cell, token_set, expected)
            if parts is None and pattern_ok:
                shaped = split_by_metric_pattern(cell)
                if shaped and all(part in token_set for part in shaped):
                    parts = shaped
            if not parts:
                continue
            replacement = " ".join(parts)
            occurrences = content.count(cell)
            if occurrences:
                content = content.replace(cell, replacement)
                recovered += occurrences
        if not recovered:
            continue
        block["content"] = content
        block["pdf_text_layer"] = {"page": page + 1, "recovered_cells": recovered}
        recovered_total += recovered
        details.append(
            {
                "section": section.get("sec_title") or "",
                "block": index,
                "page": page + 1,
                "cells": recovered,
            }
        )

    return {
        "enabled": True,
        "pages": len(pages),
        "tables": len(tables),
        "tables_recovered": len(details),
        "recovered_cells": recovered_total,
        "unmatched_tables": unmatched,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, required=True, help="source PDF")
    parser.add_argument("--tree", type=Path, required=True, help="content_tree.json")
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite the tree in place (default: inspect only)",
    )
    args = parser.parse_args(argv)

    try:
        tree = json.loads(args.tree.read_text(encoding="utf-8"))
        stats = enrich_tree(tree, args.pdf)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    print(
        f"pages={stats['pages']} tables_with_merged_cells={stats['tables']} "
        f"tables_recovered={stats['tables_recovered']} "
        f"cells={stats['recovered_cells']}"
    )
    for detail in stats["details"]:
        print(
            f"  {detail['section']} block {detail['block']}: "
            f"page {detail['page']}, {detail['cells']} cell(s)"
        )
    if not stats["recovered_cells"]:
        print("no merged cell could be split; tree unchanged")
        return 0
    if args.write:
        tmp = args.tree.with_suffix(args.tree.suffix + ".tmp")
        tmp.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, args.tree)
        print(f"written: {args.tree}")
    else:
        print("dry run: re-run with --write to rewrite the tree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
