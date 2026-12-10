#!/usr/bin/env python
"""Standalone checks for the PDF text-layer helper (pdf_text_layer.py).

Run it with the project interpreter:

    .venv/Scripts/python.exe test_pdf_text_layer.py

No pytest, no database, no model.  The first section tests the splitter with
the numbers printed on page 8 of ``pdfs/2012.09740v2.pdf``.  The second section
runs the real enrichment on Table 1 of that paper (the merged cells as MinerU
printed them) and checks the cell-level result, including that the row ledger
still sees four data rows.

The integration section is skipped when the PDF is absent (a large local
input, not a source file).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pdf_text_layer import (  # noqa: E402
    CONCAT_RE,
    enrich_tree,
    split_by_metric_pattern,
    split_concatenated,
)
from extract_pipeline import (  # noqa: E402
    build_table_units,
    check_table_rows,
    table_unit_loss,
)
from table_rows import classify_table  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

PDF = ROOT / "pdfs" / "2012.09740v2.pdf"

# Table 1 of the paper as MinerU produced it: every Result cell is three printed
# rows (accuracy / uniformity / tolerance) concatenated.
TABLE = "\n".join(
    [
        "| Dataset | Result | 0.07 | Contr0.3 | astive0.7 | 1.0 | Simple | 0.07 | HardCon0.3 | trastive0.7 | 1.0 | HardSimple |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        "| CIFAR10 | accuracy uniformity tolerance | 79.753.860.04 | 83.273.600.178 | 82.693.170.333 | 82.212.960.372 | 74.831.680.61 | 79.23.880.034 | 83.633.890.0267 | 84.193.870.030 | 84.193.860.030 | 84.843.850.030 |",
        "| CIFAR100 | accuracy uniformity tolerance | 51.823.860.10 | 56.443.600.269 | 50.993.180.331 | 48.332.960.343 | 39.312.120.39 | 50.773.870.088 | 56.553.880.124 | 57.543.870.158 | 56.773.860.172 | 55.713.860.174 |",
        "| SVHN | accuracy uniformity tolerance | 92.553.880.032 | 95.473.650.137 | 94.173.270.186 | 92.073.050.197 | 70.831.500.074 | 91.823.890.025 | 94.793.910.021 | 95.023.900.021 | 95.263.880.023 | 94.993.850.026 |",
        "| ImageNet100 | accuracy uniformity tolerance | 71.533.9170.093 | 75.103.6930.380 | 69.033.3230.427 | 63.573.080.456 | 48.091.7420.528 | 68.333.9290.067 | 74.213.9320.096 | 74.703.9270.121 | 74.283.9230.134 | 74.313.9170.157 |",
    ]
)

# Page 8 of the paper, ImageNet100 block: accuracy / uniformity / tolerance.
IMAGENET_TOKENS = {
    "71.53", "75.10", "69.03", "63.57", "48.09", "68.33", "74.21", "74.70",
    "74.28", "74.31",
    "3.917", "3.693", "3.323", "3.08", "1.742", "3.929", "3.932", "3.927",
    "3.923",
    "0.093", "0.380", "0.427", "0.456", "0.528", "0.067", "0.096", "0.121",
    "0.134", "0.157",
}
IMAGENET_CELLS = [
    "71.533.9170.093",
    "75.103.6930.380",
    "69.033.3230.427",
    "63.573.080.456",
    "48.091.7420.528",
    "68.333.9290.067",
    "74.213.9320.096",
    "74.703.9270.121",
    "74.283.9230.134",
    "74.313.9170.157",
]
IMAGENET_SPLITS = [
    ["71.53", "3.917", "0.093"],
    ["75.10", "3.693", "0.380"],
    ["69.03", "3.323", "0.427"],
    ["63.57", "3.08", "0.456"],
    ["48.09", "1.742", "0.528"],
    ["68.33", "3.929", "0.067"],
    ["74.21", "3.932", "0.096"],
    ["74.70", "3.927", "0.121"],
    ["74.28", "3.923", "0.134"],
    ["74.31", "3.917", "0.157"],
]
CIFAR10_TOKENS = {
    "79.75", "83.27", "82.69", "82.21", "74.83", "79.2", "83.63", "84.19",
    "84.84",
    "3.86", "3.60", "3.17", "2.96", "1.68", "3.88", "3.89", "3.87", "3.85",
    "0.04", "0.178", "0.333", "0.372", "0.61", "0.034", "0.0267", "0.030",
}


def main() -> int:
    failures: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if not condition:
            failures.append(f"{name}{': ' + detail if detail else ''}")
            print(f"FAIL {name} {detail}")
        else:
            print(f"ok   {name}")

    # -- splitter, with the values printed on the PDF page ------------------
    for cell, expected in zip(IMAGENET_CELLS, IMAGENET_SPLITS):
        got = split_concatenated(cell, IMAGENET_TOKENS, expected=3)
        check(f"split {cell}", got == expected, f"got {got}, want {expected}")

    cifar10 = "79.753.860.04"
    check(
        "split CIFAR10 cell",
        split_concatenated(cifar10, CIFAR10_TOKENS, expected=3)
        == ["79.75", "3.86", "0.04"],
    )
    check("single value unchanged", split_concatenated("71.53", IMAGENET_TOKENS, 3) is None)
    check("non-numeric unchanged", split_concatenated("Top-1", IMAGENET_TOKENS, 3) is None)
    check(
        "ambiguous split refused",
        split_concatenated("1.2.3", {"1.2", "3", "1", "2.3"}, expected=2) is None,
    )
    check(
        "metric pattern fallback",
        split_by_metric_pattern("71.533.9170.093") == ["71.53", "3.917", "0.093"],
    )
    check("metric pattern is narrow", split_by_metric_pattern("71.53") is None)
    check("concat regex", bool(CONCAT_RE.match("79.753.860.04")) and not CONCAT_RE.match("0.030"))

    # -- real PDF: page 8, 40 cells, four data rows --------------------------
    if not PDF.is_file():
        print("SKIP integration: PDF not present")
    else:
        tree = {
            "sections": [
                {
                    "sec_title": "5.3. Feature Quality",
                    "blocks": [{"type": "table", "content": TABLE, "caption": []}],
                }
            ]
        }
        stats = enrich_tree(tree, PDF)
        block = tree["sections"][0]["blocks"][0]
        content = block.get("content") or ""
        meta = block.get("pdf_text_layer") or {}
        check("one table matched", stats["tables_recovered"] == 1, str(stats))
        check("40 cells recovered", stats["recovered_cells"] == 40, str(stats))
        check("block page is 8", meta.get("page") == 8, str(meta))
        check("block counts 40 cells", meta.get("recovered_cells") == 40, str(meta))
        check("ImageNet100 split", "71.53 3.917 0.093" in content)
        check("CIFAR10 split", "79.75 3.86 0.04" in content)
        check("no merged ImageNet100 cell left", "71.533.9170.093" not in content)
        check("no merged CIFAR10 cell left", "79.753.860.04" not in content)
        ledger = classify_table(content)
        check(
            "ledger still sees 4 data rows",
            ledger.table_type == "numeric_results" and ledger.counts["data"] == 4,
            f"{ledger.table_type} {ledger.counts}",
        )
        check(
            "every remaining merged cell got a split",
            not [cell for cell in content.split("|") if CONCAT_RE.match(cell.strip())],
        )

        # The enriched table prints 120 values; the row check must not stop at
        # "4 rows covered" when the model read only part of the multi-metric
        # cells (the 8192-token run returned 74).
        check(
            "ledger counts 120 printed values",
            ledger.multi_metric_rows == 4 and ledger.value_count == 120,
            f"rows={ledger.multi_metric_rows} values={ledger.value_count}",
        )
        unit = build_table_units(tree)[0]
        short = check_table_rows(
            unit, 74, ledger=ledger, covered_rows=4, raw_count=74
        )
        check(
            "74 of 120 values is values_lost",
            short["loss_reason"] == "values_lost" and short["lost_values"] == 46,
            str(short),
        )
        loss = table_unit_loss(
            unit, {"row_check": short, "record_count": 74}, 0
        )
        check(
            "values_lost reaches the report",
            loss is not None and loss["reason"] == "values_lost",
            str(loss),
        )
        full = check_table_rows(
            unit, 120, ledger=ledger, covered_rows=4, raw_count=120
        )
        check(
            "120 of 120 values is complete",
            full["verdict"] == "complete" and full["loss_reason"] is None,
            str(full),
        )

        # The L5 reclassifier must see a stored 74 as values_lost too, not
        # "complete" just because all four printed rows have a record.
        import reclassify_rows

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def execute(self, sql, params=None):
                pass

            def fetchall(self):
                return [(unit.evidence_path, 74)]

        class FakeConn:
            def cursor(self):
                return FakeCursor()

        new_report, summary = reclassify_rows.reclassify(
            {}, tree, FakeConn(), 1
        )
        check(
            "reclassify flags 74/120",
            summary["values_lost"] == 1
            and new_report["lost_total"] == 1
            and new_report["lost"][0]["reason"] == "values_lost",
            str(summary),
        )

    # A normal one-value-per-cell table keeps the old row-level behaviour: the
    # multi-metric check must not start flagging every metric column.
    normal = "\n".join(
        [
            "| Model | Accuracy |",
            "| --- | --- |",
            "| A | 90.1 |",
            "| B | 91.2 |",
        ]
    )
    normal_ledger = classify_table(normal)
    check(
        "normal table has no multi-metric rows",
        normal_ledger.multi_metric_rows == 0 and normal_ledger.value_count == 2,
        f"rows={normal_ledger.multi_metric_rows} values={normal_ledger.value_count}",
    )
    normal_unit = build_table_units(
        {"sections": [{"sec_title": "x", "blocks": [{"type": "table", "content": normal}]}]}
    )[0]
    normal_check = check_table_rows(
        normal_unit, 2, ledger=normal_ledger, covered_rows=2, raw_count=2
    )
    check(
        "normal table is complete at row count",
        normal_check["verdict"] == "complete",
        str(normal_check),
    )

    print("RESULT:", "ALL GOOD" if not failures else "PROBLEM", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
