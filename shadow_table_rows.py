#!/usr/bin/env python3
"""Shadow-mode row classifier: read-only, changes nothing.

For every table in every parsed content tree this prints what the proposed
row-ledger classifier thinks the table contains, next to:

  * the old `count_table_data_rows` heuristic,
  * the number of records the extraction actually stored for that table,
  * the verdict the new classifier *would* reach.

Nothing is written to the database or to `papers.extraction_report`; the
report goes to runs/shadow_table_rows.{json,md}.  Use it to review the
reclassification before switching it on.

    ./.venv/Scripts/python.exe shadow_table_rows.py
"""
from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

import chat_agent as ca
import extract_pipeline as ep

ROOT = Path(__file__).resolve().parent
PARSED_DIR = ROOT / "parsed"
TREE_NAME = "content_tree.json"
OUT_DIR = ROOT / "runs"
OUT_JSON = OUT_DIR / "shadow_table_rows.json"
OUT_MD = OUT_DIR / "shadow_table_rows.md"

NON_WORD_RE = re.compile(r"[^0-9a-z一-鿿]+")
BLANK_CELLS = {"", "-", "–", "—", "n/a", "na", "null", "/", "n.a."}
IDENTIFIER_RE = re.compile(
    r"\b(method|methods|model|models|loss|losses|architecture|arch|dataset|"
    r"datasets|task|tasks|setting|settings|name|backbone|optimizer|"
    r"augmentation|augment|approach|type|category|split|domain|data)\b",
    re.I,
)
CONFIG_RE = re.compile(
    r"(#?\s*epochs?|epochs?|#?\s*crops?|batch|learning\s*rate|\blr\b|"
    r"dropout|resolution|steps?|iterations?|schedule|warmup|weight\s*decay)",
    re.I,
)
METRIC_RE = re.compile(
    r"(acc|accuracy|iou|miou|bleu|f1|ppl|perplexity|mse|mae|rmse|auc|auroc|"
    r"fid|score|rate|top\s*-?\s*[15]|mce|psnr|ssim|params?|flops?|"
    r"time|runtime|memory|latency|cost|dice|wer|rouge|meteor|\bmap\b|"
    r"precision|recall|rmsd|docking|spearman|pearson|ece|ece)",
    re.I,
)
GROUP_LABEL_RE = re.compile(
    r"(methods?|models?|settings?|continued|续表|方法|模型|设置)\b.*[:：]\s*$",
    re.I,
)
NUMBER_RE = re.compile(r"^[\s\d.,%±+\-*/eE()\[\]]+$")


def normalise(value: str) -> str:
    return NON_WORD_RE.sub("", value.lower())


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().replace("\x00", "")


def is_numeric_cell(text: str) -> bool:
    """True only for cells that are essentially a number.

    "45.7", "78.7%", "$600^‡$", "3.3 · 10^18" pass; "Top-1", "ViT-B/16",
    "Methods using ViT-B:" do not.  Keeping this strict is what stops model
    names and sample text from being counted as data.
    """
    value = clean_text(text)
    if not value or value.lower() in BLANK_CELLS:
        return False
    value = value.replace("$", "").replace("^", "").replace("_", "")
    value = value.replace("{", "").replace("}", "")
    value = re.sub(r"[*†‡↑↓]", "", value)
    value = value.replace("·", " ").replace("×", " ")
    if not re.search(r"\d", value):
        return False
    return bool(NUMBER_RE.match(value))


@dataclass
class Cell:
    text: str
    colspan: int = 1
    rowspan: int = 1
    is_th: bool = False


@dataclass
class Row:
    index: int
    cells: list[Cell]
    is_th: bool = False


@dataclass
class Ledger:
    table_type: str = "unparseable"
    rows: list[Row] = field(default_factory=list)
    header_rows: int = 0
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "header": 0,
            "group": 0,
            "blank": 0,
            "data": 0,
            "config_only": 0,
            "no_value": 0,
            "unparseable": 0,
        }
    )
    metric_columns: list[int] = field(default_factory=list)
    column_kinds: list[str] = field(default_factory=list)
    method: str = ""
    confidence: str = "ambiguous"
    notes: list[str] = field(default_factory=list)
    data_rows: list[dict[str, Any]] = field(default_factory=list)


def parse_table(text: str) -> tuple[list[Row], str]:
    if "<table" in text.lower():
        soup = BeautifulSoup(text, "lxml")
        rows: list[Row] = []
        for tr in soup.find_all("tr"):
            cells = []
            for cell in tr.find_all(["td", "th"], recursive=False):
                cells.append(
                    Cell(
                        text=clean_text(cell.get_text(" ", strip=True)),
                        colspan=int(cell.get("colspan", 1) or 1),
                        rowspan=int(cell.get("rowspan", 1) or 1),
                        is_th=cell.name == "th",
                    )
                )
            if cells:
                rows.append(
                    Row(
                        index=len(rows),
                        cells=cells,
                        is_th=any(cell.is_th for cell in cells),
                    )
                )
        return rows, "html"

    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        rows.append(
            Row(
                index=len(rows),
                cells=[Cell(text=cell) for cell in cells],
                is_th=False,
            )
        )
    return rows, "markdown"


def row_has_number(row: Row) -> bool:
    return any(is_numeric_cell(cell.text) for cell in row.cells)


def header_rows(rows: list[Row]) -> int:
    if not rows:
        return 0
    # Explicit <th> rows.
    explicit = 0
    for row in rows[:3]:
        if row.is_th:
            explicit += 1
        else:
            break
    if explicit:
        return explicit

    first = rows[0]
    # A leading row that spans columns is the top of a two-level header: the
    # sub-labels are on the row below it.
    if any(cell.colspan > 1 for cell in first.cells) and not row_has_number(first):
        count = 1
        for row in rows[1:3]:
            if row_has_number(row):
                break
            if any(cell.colspan > 1 for cell in row.cells):
                count += 1
            else:
                count += 1
                break
        return count

    # MinerU writes most headers as <td>; a first row with no numeric cell is
    # the header.  If it already carries a number, treat it as data.
    if not row_has_number(first):
        return 1
    return 0


def header_texts(rows: list[Row], count: int, width: int) -> list[str]:
    texts = [""] * width
    for row in rows[:count]:
        column = 0
        for cell in row.cells:
            for offset in range(cell.colspan):
                if column + offset < width:
                    texts[column + offset] = (
                        (texts[column + offset] + " " + cell.text).strip()
                    )
            column += cell.colspan
    return texts


def classify_columns(
    headers: list[str],
    body: list[Row],
    width: int,
) -> tuple[list[str], list[int], list[str]]:
    kinds: list[str] = []
    notes: list[str] = []
    for index in range(width):
        header = headers[index] if index < len(headers) else ""
        values = []
        for row in body:
            if index < len(row.cells):
                values.append(row.cells[index].text)
        numeric = sum(1 for value in values if is_numeric_cell(value))
        ratio = numeric / len(values) if values else 0.0
        if IDENTIFIER_RE.search(header):
            kind = "identifier"
        elif CONFIG_RE.search(header):
            kind = "config"
        elif METRIC_RE.search(header):
            kind = "metric"
        elif ratio >= 0.5 and index > 0:
            kind = "metric"
            notes.append(f"column {index} inferred as metric from {numeric}/{len(values)} numeric cells")
        else:
            kind = "other"
        kinds.append(kind)
    metric_columns = [i for i, kind in enumerate(kinds) if kind == "metric"]
    return kinds, metric_columns, notes


def classify_table(text: str) -> Ledger:
    ledger = Ledger()
    try:
        rows, method = parse_table(text)
    except Exception as exc:
        ledger.method = "parse-error"
        ledger.notes.append(str(exc))
        ledger.counts["unparseable"] = 1
        return ledger
    ledger.rows = rows
    ledger.method = method
    if not rows:
        ledger.table_type = "empty"
        ledger.confidence = "certain"
        return ledger

    width = max(sum(cell.colspan for cell in row.cells) for row in rows)
    header_count = header_rows(rows)
    ledger.header_rows = header_count
    headers = header_texts(rows, header_count, width)
    body = rows[header_count:]
    kinds, metric_columns, column_notes = classify_columns(headers, body, width)
    ledger.column_kinds = kinds
    ledger.metric_columns = metric_columns
    ledger.notes.extend(column_notes)

    # Table type before the row loop: a table with no metric column is a
    # sample/qualitative table, not a result table; its rows are not expected
    # to produce records.
    any_number = any(row_has_number(row) for row in body)
    if ep.THEORETICAL_TABLE_RE.search(text):
        ledger.table_type = "theory"
    elif not metric_columns:
        ledger.table_type = "qualitative" if not any_number else "no_metric_column"
    else:
        ledger.table_type = "numeric_results"

    ledger.counts["header"] = header_count
    group_label = ""
    for row in body:
        cells = row.cells
        texts = [cell.text for cell in cells]
        non_empty = [text for text in texts if text and text.lower() not in BLANK_CELLS]
        if not non_empty:
            ledger.counts["blank"] += 1
            continue
        if all(
            (not text) or text.lower() in BLANK_CELLS or is_numeric_cell(text)
            for text in texts
        ) and not row_has_number(row):
            ledger.counts["blank"] += 1
            continue
        is_group = False
        if any(cell.colspan > 1 for cell in cells) and not any(
            is_numeric_cell(cells[i].text)
            for i in metric_columns
            if i < len(cells)
        ):
            is_group = True
        elif len(non_empty) == 1:
            is_group = True
        elif GROUP_LABEL_RE.search(" ".join(texts)):
            is_group = True
        if is_group:
            ledger.counts["group"] += 1
            if non_empty:
                group_label = non_empty[0]
            continue

        numeric_metrics = [
            (i, headers[i] if i < len(headers) else "", cells[i].text)
            for i in metric_columns
            if i < len(cells) and is_numeric_cell(cells[i].text)
        ]
        if numeric_metrics:
            ledger.counts["data"] += 1
            identity = texts[0] if texts else ""
            if group_label:
                identity = f"{group_label} / {identity}"
            ledger.data_rows.append(
                {
                    "index": row.index,
                    "identity": identity,
                    "metrics": [{"column": i, "header": h, "value": v} for i, h, v in numeric_metrics],
                }
            )
            continue
        numeric_any = any(is_numeric_cell(text) for text in texts)
        if numeric_any:
            ledger.counts["config_only"] += 1
        else:
            ledger.counts["no_value"] += 1

    if ledger.table_type == "numeric_results" and ledger.counts["data"] == 0:
        ledger.table_type = "no_metric_values"

    explicit_metric = any(METRIC_RE.search(h) for h in headers)
    if ledger.table_type in ("qualitative", "theory", "empty"):
        ledger.confidence = "certain"
    elif explicit_metric and method in ("html", "markdown"):
        ledger.confidence = "certain"
    elif metric_columns:
        ledger.confidence = "heuristic"
    else:
        ledger.confidence = "ambiguous"
    return ledger


def load_papers(conn) -> tuple[dict[str, int], dict[int, set[str]]]:
    by_title: dict[str, int] = {}
    read_empty: dict[int, set[str]] = {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, title, coalesce(content_tree ->> 'title', ''),"
            "       extraction_report FROM papers"
        )
        for paper_id, title, tree_title, report in cur.fetchall():
            for value in (title, tree_title):
                if value:
                    by_title[normalise(value)] = paper_id
            read_empty[paper_id] = set(
                (report or {}).get("tables_read_empty") or []
            )
    return by_title, read_empty


def records_by_path(conn, paper_id: int | None) -> dict[str, dict[str, int]]:
    if paper_id is None:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT evidence_path #>> '{}', count(*), count(DISTINCT model_name)
            FROM experiments WHERE paper_id = %s GROUP BY 1
            """,
            (paper_id,),
        )
        return {
            path: {"records": int(records), "models": int(models)}
            for path, records, models in cur.fetchall()
        }


def shadow_verdict(
    ledger: Ledger,
    old: int | None,
    stored: dict[str, int] | None,
    imported: bool,
    read_empty: bool = False,
) -> str:
    if not imported:
        return "not_in_db"
    records = (stored or {}).get("records", 0)
    data = ledger.counts["data"]
    if read_empty and records == 0:
        # The model read the table and answered "nothing measurable here".
        # That verdict outranks the structural classifier, exactly as it does
        # in check_table_rows.
        return "read_empty"
    if ledger.table_type in ("qualitative", "theory", "empty"):
        return "exempt"
    if ledger.table_type == "unparseable":
        return "needs_review"
    if ledger.confidence == "ambiguous":
        return "needs_review"
    if data == 0:
        return "exempt"
    if records < data:
        return "rows_lost"
    if old is not None and old > data:
        return "benign_skips"
    return "complete"


def main() -> int:
    dsn = os.getenv("DATABASE_URL", ca.DEFAULT_DSN)
    conn = ca.connect_readonly(dsn)
    try:
        by_title, read_empty_by_paper = load_papers(conn)
        results = []
        for tree_path in sorted(PARSED_DIR.glob(f"*/{TREE_NAME}")):
            stem = tree_path.parent.name
            tree = json.loads(tree_path.read_text(encoding="utf-8"))
            paper_id = by_title.get(normalise(tree.get("title") or stem))
            stored = records_by_path(conn, paper_id)
            empty_paths = read_empty_by_paper.get(paper_id, set())
            units = ep.build_table_units(tree)
            for unit in units:
                ledger = classify_table(unit.table)
                old = ep.count_table_data_rows(unit.table)
                row_records = stored.get(unit.evidence_path)
                verdict = shadow_verdict(
                    ledger,
                    old,
                    row_records,
                    paper_id is not None,
                    unit.evidence_path in empty_paths,
                )
                results.append(
                    {
                        "paper": stem,
                        "paper_id": paper_id,
                        "section": unit.sec_title,
                        "block_index": unit.block_index,
                        "evidence_path": unit.evidence_path,
                        "format": ledger.method,
                        "table_type": ledger.table_type,
                        "confidence": ledger.confidence,
                        "old_count": old,
                        "header": ledger.counts["header"],
                        "group": ledger.counts["group"],
                        "blank": ledger.counts["blank"],
                        "data": ledger.counts["data"],
                        "config_only": ledger.counts["config_only"],
                        "no_value": ledger.counts["no_value"],
                        "metric_columns": ledger.metric_columns,
                        "column_kinds": ledger.column_kinds,
                        "records": (row_records or {}).get("records", 0),
                        "distinct_models": (row_records or {}).get("models", 0),
                        "verdict": verdict,
                        "notes": ledger.notes,
                        "preview": " ".join(
                            cell.text for cell in (ledger.rows[ledger.header_rows].cells if len(ledger.rows) > ledger.header_rows else [])
                        )[:120],
                    }
                )
    finally:
        conn.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    md = [
        "# Shadow row classifier",
        "",
        f"- tables: {len(results)}",
        "- `old` is `count_table_data_rows`; `data` is the new row ledger; "
        "`rec` is the stored experiment records.",
        "",
        "| paper | section | block | fmt | type | conf | old | data | grp | rec | verdict |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in results:
        md.append(
            f"| {cell(row['paper'])} | {cell(row['section'][:60])} | "
            f"{row['block_index']} | {cell(row['format'])} | "
            f"{cell(row['table_type'])} | {cell(row['confidence'])} | "
            f"{row['old_count']} | {row['data']} | {row['group']} | "
            f"{row['records']} | {cell(row['verdict'])} |"
        )
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")

    from collections import Counter

    types = Counter(r["table_type"] for r in results)
    verdicts = Counter(r["verdict"] for r in results)
    changed = [r for r in results if r["old_count"] != r["data"]]
    print(f"tables: {len(results)}")
    print("table types:", dict(types))
    print("shadow verdicts:", dict(verdicts))
    print(f"old_count != new data: {len(changed)}")
    print()
    header = (
        f"{'paper':15s} {'sec/block':30s} {'fmt':4s} {'type':16s} "
        f"{'conf':9s} {'old':>4s} {'data':>4s} {'grp':>3s} "
        f"{'rec':>4s} {'verdict':12s} preview"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        if row["old_count"] == row["data"] and row["verdict"] == "complete":
            continue
        print(
            f"{row['paper']:15s} "
            f"{(row['section'][:24] + ':' + str(row['block_index'])):30s} "
            f"{row['format'][:4]:4s} {row['table_type']:16s} "
            f"{row['confidence']:9s} {str(row['old_count']):>4s} "
            f"{row['data']:>4d} {row['group']:>3d} {row['records']:>4d} "
            f"{row['verdict']:12s} {row['preview'][:60]}"
        )
    print(f"\nJSON: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
