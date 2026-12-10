"""Structural row ledger for a paper table.

This is the deterministic half of the row-level data-quality check: it parses
the HTML/Markdown table the model was shown and says which printed rows are
headers, group labels, blank rows and real data rows.

It does not decide whether the model lost rows.  It gives `check_table_rows`
the denominator -- names, not a bare ``<tr>`` count -- and a row identity per
data row so the extraction can tell two same-valued rows apart.  It also counts
printed metric values: a cell labelled ``accuracy uniformity tolerance`` whose
result cell prints ``79.75 3.86 0.04`` is three values, not one, so a partly
read multi-metric cell is visible to the extraction.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

THEORETICAL_RE = re.compile(
    r"\bcomplexity\b|O\s*\(\s*[nN1][\s\)\^]", re.IGNORECASE
)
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
    r"precision|recall|rmsd|docking|spearman|pearson|ece|"
    r"uniformity|tolerance)",
    re.I,
)
# A printed cell that is exactly a list of metric names, as MinerU leaves it
# when it merges three printed rows into one table cell:
# "accuracy uniformity tolerance".  Only a cell made entirely of these names
# is treated as a multi-metric label, so "Top-1 accuracy" (one metric) and prose
# containing "accuracy" are not.
MULTI_METRIC_NAMES = frozenset(
    {
        "accuracy", "uniformity", "tolerance", "precision", "recall", "f1",
        "bleu", "ppl", "auroc", "auc", "ece", "mce", "wer", "rouge", "meteor",
        "dice", "iou", "miou", "mse", "mae", "rmse", "psnr", "ssim",
    }
)
VALUE_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+")
GROUP_LABEL_RE = re.compile(
    r"(methods?|models?|settings?|continued|续表|方法|模型|设置)\b.*[:：]\s*$",
    re.I,
)
NUMBER_RE = re.compile(r"^[\s\d.,%±+\-*/eE()\[\]]+$")
NON_WORD_RE = re.compile(r"[^0-9a-z一-鿿]+")
# A header row can have numeric cells when its columns are labels ("0.05",
# "0.07", "EN-DE"); its first cell is still the header keyword.
HEADER_FIRST_CELLS = frozenset(
    {
        "dataset", "datasets", "model", "models", "method", "methods",
        "loss", "losses", "architecture", "task", "tasks", "setting",
        "settings", "name", "backbone", "optimizer", "augmentation",
        "type", "category", "split", "domain", "data",
    }
)


def normalise(value: Any) -> str:
    """Lower-case, punctuation-free form used to compare row identities."""
    text = "" if value is None else str(value)
    return NON_WORD_RE.sub("", text.lower())


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip().replace("\x00", "")


def multi_metric_names(text: str) -> list[str]:
    """Return the metric names when a cell is exactly such a list.

    ``"accuracy uniformity tolerance"`` -> three names; a normal value cell, a
    prose sentence, or a single metric label returns ``[]``.
    """
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", (text or "").lower())
    if len(tokens) < 2:
        return []
    return tokens if all(token in MULTI_METRIC_NAMES for token in tokens) else []


def is_numeric_cell(text: str) -> bool:
    """True only for cells that are essentially a number.

    "45.7", "78.7%", "$600^‡$" and "3.3 · 10^18" pass; "Top-1", "ViT-B/16"
    and "Methods using ViT-B:" do not.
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
    # Printed metric values, not cells: a cell holding
    # "79.75 3.86 0.04" counts as three.  Only rows whose label cell names
    # several metrics and whose cells carry that many numbers contribute a
    # multiplicity; every other row contributes one value per metric cell.
    value_count: int = 0
    multi_metric_rows: int = 0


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
            Row(index=len(rows), cells=[Cell(text=cell) for cell in cells])
        )
    return rows, "markdown"


def row_has_number(row: Row) -> bool:
    return any(is_numeric_cell(cell.text) for cell in row.cells)


def header_rows(rows: list[Row]) -> int:
    if not rows:
        return 0
    explicit = 0
    for row in rows[:3]:
        if row.is_th:
            explicit += 1
        else:
            break
    if explicit:
        return explicit

    first = rows[0]
    first_cell = clean_text(first.cells[0].text) if first.cells else ""
    if first_cell.lower() in HEADER_FIRST_CELLS and row_has_number(first):
        # "dataset | 0.05 | 0.07 | ..." is a header whose column labels happen
        # to look numeric; it is not a data row.
        return 1
    if any(cell.colspan > 1 for cell in first.cells) and not row_has_number(first):
        count = 1
        for row in rows[1:3]:
            if row_has_number(row):
                break
            count += 1
            if not any(cell.colspan > 1 for cell in row.cells):
                break
        return count

    # MinerU writes most headers as <td>; a first row with no numeric cell is
    # the header.  A first row that already carries a number is data.
    return 0 if row_has_number(first) else 1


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
    headers: list[str], body: list[Row], width: int
) -> tuple[list[str], list[int], list[str]]:
    kinds: list[str] = []
    notes: list[str] = []
    for index in range(width):
        header = headers[index] if index < len(headers) else ""
        values = [
            row.cells[index].text
            for row in body
            if index < len(row.cells)
        ]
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
            notes.append(
                f"column {index} inferred as metric from {numeric}/{len(values)} "
                "numeric cells"
            )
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

    any_number = any(row_has_number(row) for row in body)
    if THEORETICAL_RE.search(text):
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
        non_empty = [
            text for text in texts if text and text.lower() not in BLANK_CELLS
        ]
        if not non_empty:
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
            identity = texts[0] if texts else f"row {row.index}"
            if group_label:
                identity = f"{group_label} / {identity}"
            # A row is identified by its printed cells, not its position, so
            # two rows with the same first cell (two "CNN(16x)") stay distinct.
            signature = " | ".join(
                text for text in texts if text and text.lower() not in BLANK_CELLS
            )
            values = [value for _, _, value in numeric_metrics]
            multiplicity = 1
            for text in texts:
                names = multi_metric_names(text)
                if len(names) >= 2:
                    multiplicity = len(names)
                    break
            # Only trust the multi-metric label when every result cell really
            # carries that many numbers.  A merged "79.753.860.04" has one
            # token, so an unenriched tree keeps the old one-value-per-cell
            # count; after pdf_text_layer splits it, the count is three.
            if multiplicity > 1 and all(
                len(VALUE_TOKEN_RE.findall(value)) == multiplicity
                for value in values
            ):
                row_values = len(values) * multiplicity
                ledger.multi_metric_rows += 1
            else:
                multiplicity = 1
                row_values = len(values)
            ledger.value_count += row_values
            ledger.data_rows.append(
                {
                    "index": row.index,
                    "identity": identity,
                    "signature": signature,
                    "metrics": [
                        {"column": i, "header": h, "value": v}
                        for i, h, v in numeric_metrics
                    ],
                    "value_count": row_values,
                    "multiplicity": multiplicity,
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
