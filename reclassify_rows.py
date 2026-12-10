#!/usr/bin/env python3
"""L5: reclassify the row-level verdicts of already-imported papers.

The row ledger is new; old reports either predate the report column or were
written by the unit-level audit, which cannot see a table that stored *some*
rows.  This script recomputes each table's data rows from the tree stored in
`papers.content_tree` and compares them with the rows actually stored.

It changes no extracted row.  It rewrites only `papers.extraction_report` and
`papers.status`, and only with `--apply`; without it the changes are printed
and nothing is written.

    # preview every paper
    ./.venv/Scripts/python.exe reclassify_rows.py

    # write the reports
    ./.venv/Scripts/python.exe reclassify_rows.py --apply

    # one paper
    ./.venv/Scripts/python.exe reclassify_rows.py --paper-id 12 --apply
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any

import psycopg2

import chat_agent as ca
import extract_pipeline as ep
from table_rows import classify_table

ROW_REASONS = {
    "rows_lost",
    "values_lost",
    "rows_unusable",
    "identity_missing",
    "row_conflict",
    "unverified_partial",
}


def stored_counts(conn, paper_id: int) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT evidence_path #>> '{}', count(*)
            FROM experiments WHERE paper_id = %s GROUP BY 1
            """,
            (paper_id,),
        )
        return {path: int(count) for path, count in cur.fetchall()}


def reclassify(report: dict[str, Any] | None, tree: dict[str, Any], conn, paper_id: int) -> tuple[dict, dict]:
    """Return (new_report, summary).  Reads the DB, writes nothing."""
    report = dict(report or {})
    stored = stored_counts(conn, paper_id)
    read_empty = set(report.get("tables_read_empty") or [])
    prior = report.get("lost") or []
    prior_tables = {
        str(entry.get("evidence_path")): entry
        for entry in prior
        if entry.get("kind") == "table"
    }
    kept_non_tables = [
        entry for entry in prior if entry.get("kind") != "table"
    ]

    lost: list[dict[str, Any]] = list(kept_non_tables)
    benign = 0
    unverified = 0
    values_lost = 0
    not_in_db = 0
    complete = 0
    dropped: list[dict[str, Any]] = []
    for unit in ep.build_table_units(tree):
        path = unit.evidence_path
        records = stored.get(path, 0)
        old = prior_tables.get(path)
        ledger = classify_table(unit.table)
        data = ledger.counts.get("data", 0)
        expected = (
            ledger.value_count
            if ledger.multi_metric_rows and ledger.value_count
            else data
        )

        if path in read_empty and records == 0:
            benign += 1
            if old is not None:
                dropped.append(
                    {"evidence_path": path, "was": old.get("reason"), "now": "read_empty"}
                )
            continue
        if ledger.table_type in ("qualitative", "theory", "empty") or data == 0:
            benign += 1
            if old is not None:
                dropped.append(
                    {
                        "evidence_path": path,
                        "was": old.get("reason"),
                        "now": ledger.table_type,
                    }
                )
            continue
        if records >= expected:
            complete += 1
            if old is not None and old.get("reason") in ROW_REASONS:
                benign += 1
                dropped.append(
                    {
                        "evidence_path": path,
                        "was": old.get("reason"),
                        "now": "complete",
                    }
                )
            continue
        if records == 0:
            not_in_db += 1
            lost.append(
                ep.unit_loss(
                    "table",
                    path,
                    "not_in_db",
                    f"the table prints {data} data row(s), none stored",
                )
            )
            continue
        if expected > data and records >= data:
            values_lost += 1
            detail = (
                f"table prints {expected} metric value(s) across "
                f"{ledger.multi_metric_rows} multi-metric row(s), "
                f"{records} stored"
            )
            if old is not None and old.get("reason") in ROW_REASONS:
                entry = dict(old)
                entry["reason"] = "values_lost"
                entry["detail"] = (detail + "; " + str(old.get("detail") or "")).strip()
            else:
                entry = ep.unit_loss("table", path, "values_lost", detail)
                entry["state"] = "open"
                entry["attempts"] = int((old or {}).get("attempts") or 0)
            lost.append(entry)
            continue
        unverified += 1
        if old is not None and old.get("reason") in ROW_REASONS:
            entry = dict(old)
            entry["detail"] = (
                f"table prints {data} data row(s), {records} stored; "
                + str(old.get("detail") or "")
            ).strip()
            lost.append(entry)
        else:
            entry = ep.unit_loss(
                "table",
                path,
                "unverified_partial",
                f"table prints {data} data row(s), {records} stored; row "
                "identity was not recorded by the old import, so a re-read is "
                "needed to tell a model omission from a dedupe loss",
            )
            entry["state"] = "open"
            entry["attempts"] = int((old or {}).get("attempts") or 0)
            lost.append(entry)

    notes = dict(report.get("notes") or {})
    notes["reclassify"] = {
        "version": 1,
        "tables": len(ep.build_table_units(tree)),
        "complete": complete,
        "benign_or_exempt": benign,
        "not_in_db": not_in_db,
        "values_lost": values_lost,
        "unverified_partial": unverified,
        "dropped": dropped,
    }
    new_report = {
        **report,
        "version": ep.REPORT_VERSION,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "reclassify",
        "reclassify_version": 1,
        "legacy": {
            "mode": report.get("mode"),
            "lost_total": report.get("lost_total"),
        },
        "lost_total": len(lost),
        "lost": lost,
        "notes": notes,
        "repair": (
            "re-run this content tree with --resume to retry exactly these "
            "units; a table marked unverified_partial is re-read with the "
            "source_row prompt so duplicate-valued rows are not deduped"
        ),
    }
    summary = {
        "complete": complete,
        "benign": benign,
        "not_in_db": not_in_db,
        "values_lost": values_lost,
        "unverified": unverified,
        "lost_total": len(lost),
    }
    return new_report, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the reports")
    parser.add_argument("--paper-id", type=int, default=None)
    args = parser.parse_args(argv)

    dsn = os.getenv("DATABASE_URL", ca.DEFAULT_DSN)
    conn = (
        psycopg2.connect(dsn)
        if args.apply
        else ca.connect_readonly(dsn)
    )
    if args.apply:
        conn.autocommit = False
    try:
        with conn.cursor() as cur:
            sql = (
                "SELECT id, title, status, extraction_report, content_tree"
                " FROM papers"
            )
            params: tuple[Any, ...] = ()
            if args.paper_id is not None:
                sql += " WHERE id = %s"
                params = (args.paper_id,)
            sql += " ORDER BY id"
            cur.execute(sql, params)
            papers = cur.fetchall()

        changed = 0
        for paper_id, title, status, report, tree in papers:
            if tree is None:
                print(f"[{paper_id}] {str(title)[:55]} -- no stored tree, skip")
                continue
            old_status = status
            new_report, summary = reclassify(report, tree, conn, paper_id)
            new_status = "partial" if new_report["lost_total"] else "done"
            print(
                f"[{paper_id}] {str(title)[:55]}  {old_status} -> {new_status}  "
                f"lost {summary['lost_total']}  "
                f"(complete={summary['complete']} benign={summary['benign']} "
                f"not_in_db={summary['not_in_db']} "
                f"values_lost={summary['values_lost']} "
                f"unverified={summary['unverified']})"
            )
            if old_status != new_status:
                changed += 1
            if args.apply:
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE papers SET status = %s, extraction_report = %s,"
                        " updated_at = NOW() WHERE id = %s",
                        (new_status, ep.as_jsonb(new_report), paper_id),
                    )
        if args.apply:
            conn.commit()
            print(f"\nApplied: {changed} paper status change(s) written.")
        else:
            print(f"\nDry run: {changed} paper status change(s) would be written.")
            print("Re-run with --apply to write them.")
        return 0
    except Exception as exc:
        if args.apply:
            conn.rollback()
        print(f"ERROR: {exc}")
        return 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
