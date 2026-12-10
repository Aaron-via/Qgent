#!/usr/bin/env python3
"""Parse a MinerU-produced Markdown file into a structured content tree (JSON).

The Markdown is scanned line by line; no model inference and no third-party
Markdown parser are involved. Recognised blocks:

    text      paragraph (consecutive non-blank lines merged)
    table     pipe table rows, or a raw HTML <table>...</table>
    image     Markdown image with an inline data: URI (base64 body kept as-is)
    equation  $$ ... $$ display math
    code      fenced code block
    footnote  MinerU <small>...</small> page footnote (tags stripped)

No caption is bound while the Markdown is scanned: every caption line stays a
normal text block, in its original position.  Once the tree is built, a second
pass gives each table its caption candidates -- the nearest text above and the
nearest text below, with images, equations and other tables skipped.  The
candidate labelled "Table N:" wins over "Figure N:", which wins over unlabelled
text; a tie keeps both, in document order, and the extraction stage decides
which one describes the table (see `attach_caption_candidates`).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^[ \t]*(```|~~~)")
DISPLAY_MATH_RE = re.compile(r"^[ \t]*\$\$")
HTML_TABLE_RE = re.compile(r"^[ \t]*<table\b", re.IGNORECASE)
FOOTNOTE_RE = re.compile(r"^[ \t]*<small\b", re.IGNORECASE)
TABLE_ROW_RE = re.compile(r"^[ \t]*\|.*\|[ \t]*$")
# Base64 payloads never contain whitespace or ")", so [^)\s]+ is safe on
# multi-hundred-KB lines and avoids a backtracking scan over the whole string.
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*(data:image/[^)\s]+)\s*\)")
# A caption label is a label followed by punctuation, the end of the line, or
# nothing that reads as a word: "Table 2 shows ..." is a sentence about a
# table, while "Table 2.", "Table 2:", "Table 2," and a bare "Table 2" are all
# caption labels.  The check is done after the match because an optional
# sub-label ("Table 2(a)") would otherwise let a backtracking regex skip the
# label and accept the following word.
CAPTION_LABEL_RE = re.compile(
    r"^(?P<kind>Table|表|Fig(?:ure)?s?\.?|图)\s*\d+(?:[.\-]\d+)*[A-Za-z]?"
    r"\s*(?:\([A-Za-z0-9]+\))?",
    re.IGNORECASE,
)
# The label's number must be followed by a separator or the end of the text:
# "Fig. 11" (the dot belongs to "Fig."), not the character after "Fig".
# A following parenthesis is prose -- "Fig. 11 (in Appendix C) shows ...".
CAPTION_SEPARATORS = frozenset(".:：")
END_PUNCT_RE = re.compile(r"[.!?;:…。！？；：]\s*[\)\]\"'”’]?$")


def caption_label_kind(text: str) -> str | None:
    """Return "table" or "figure" when text starts with a caption label."""
    stripped = text.strip()
    match = CAPTION_LABEL_RE.match(stripped)
    if not match:
        return None
    rest = stripped[match.end() :].lstrip()
    if rest and rest[0] not in CAPTION_SEPARATORS:
        return None
    label = match.group("kind").lower()
    return "figure" if label.startswith("fig") or label == "图" else "table"
TAG_RE = re.compile(r"<[^>]+>")


def strip_tags(text: str) -> str:
    return html.unescape(TAG_RE.sub("", text)).strip()


def is_blank(line: str) -> bool:
    return not line.strip()


class ContentTreeBuilder:
    def __init__(self) -> None:
        self.title = ""
        self.sections: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._paragraph: list[str] = []

    # -- container helpers --------------------------------------------------
    def _section(self) -> dict[str, Any]:
        if self._current is None:
            # Content appearing before the first "##" heading (copyright line,
            # authors, affiliation footnotes) gets its own leading section.
            self._current = {"sec_title": "Preamble", "blocks": []}
            self.sections.append(self._current)
        return self._current

    def _start_section(self, title: str) -> None:
        self._current = {"sec_title": title, "blocks": []}
        self.sections.append(self._current)

    def _add_block(self, block: dict[str, Any]) -> None:
        self._section()["blocks"].append(block)

    def _flush_paragraph(self) -> None:
        if self._paragraph:
            content = "\n".join(self._paragraph).strip()
            self._paragraph.clear()
            if content:
                self._add_block({"type": "text", "content": content})

    # -- main entry ---------------------------------------------------------
    def parse(self, lines: list[str], stitch: bool = True) -> dict[str, Any]:
        i, n = 0, len(lines)
        while i < n:
            raw = lines[i].rstrip("\r\n")
            stripped = raw.strip()

            if is_blank(raw):
                self._flush_paragraph()
                i += 1
                continue

            # Fenced code ---------------------------------------------------
            fence = FENCE_RE.match(raw)
            if fence:
                self._flush_paragraph()
                marker = fence.group(1)
                body = [raw]
                i += 1
                while i < n:
                    body.append(lines[i].rstrip("\r\n"))
                    if lines[i].strip().startswith(marker):
                        i += 1
                        break
                    i += 1
                self._add_block({"type": "code", "content": "\n".join(body)})
                continue

            # Heading -------------------------------------------------------
            heading = HEADING_RE.match(raw)
            if heading:
                self._flush_paragraph()
                level, title = len(heading.group(1)), heading.group(2).strip()
                if level == 1 and not self.title:
                    self.title = title
                else:
                    self._start_section(title)
                i += 1
                continue

            # Display math --------------------------------------------------
            if DISPLAY_MATH_RE.match(raw):
                self._flush_paragraph()
                inner = stripped[2:]
                if inner.endswith("$$") and len(inner) >= 2:
                    equation = inner[:-2].strip()
                    i += 1
                else:
                    body = [inner] if inner else []
                    i += 1
                    while i < n:
                        line = lines[i].rstrip("\r\n")
                        i += 1
                        if line.strip().endswith("$$"):
                            tail = line.strip()[:-2].strip()
                            if tail:
                                body.append(tail)
                            break
                        body.append(line)
                    equation = "\n".join(body).strip()
                self._add_block({"type": "equation", "content": equation})
                continue

            # Image(s) ------------------------------------------------------
            images = list(IMAGE_RE.finditer(raw))
            if images:
                self._flush_paragraph()
                for match in images:
                    self._add_block(
                        {"type": "image", "content": match.group(1), "caption": None}
                    )
                i += 1
                continue

            # HTML table ----------------------------------------------------
            if HTML_TABLE_RE.match(raw):
                self._flush_paragraph()
                body = [raw]
                i += 1
                while i < n and "</table>" not in body[-1].lower():
                    body.append(lines[i].rstrip("\r\n"))
                    i += 1
                self._add_block(
                    {"type": "table", "content": "\n".join(body), "caption": []}
                )
                continue

            # Markdown pipe table -------------------------------------------
            if TABLE_ROW_RE.match(raw):
                self._flush_paragraph()
                rows: list[str] = []
                while i < n and TABLE_ROW_RE.match(lines[i].rstrip("\r\n")):
                    rows.append(lines[i].rstrip("\r\n").strip())
                    i += 1
                self._add_block(
                    {"type": "table", "content": "\n".join(rows), "caption": []}
                )
                continue

            # Footnote ------------------------------------------------------
            if FOOTNOTE_RE.match(raw):
                self._flush_paragraph()
                body: list[str] = [raw]
                while "</small>" not in body[-1].lower() and i + 1 < n:
                    i += 1
                    body.append(lines[i].rstrip("\r\n"))
                self._add_block({"type": "footnote", "content": strip_tags("\n".join(body))})
                i += 1
                continue

            # Ordinary text -------------------------------------------------
            self._paragraph.append(stripped)
            i += 1

        self._flush_paragraph()
        tree = strip_nul(self._tree())
        if stitch:
            stitch_split_paragraphs(tree)
        attach_caption_candidates(tree)
        return tree

    def _tree(self) -> dict[str, Any]:
        return {"title": self.title, "sections": self.sections}


def strip_nul(value: Any) -> Any:
    """Remove NUL characters; PostgreSQL's JSONB cannot store them."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [strip_nul(item) for item in value]
    if isinstance(value, dict):
        return {strip_nul(key): strip_nul(item) for key, item in value.items()}
    return value


def caption_rank(text: str) -> int:
    """2 for a table label, 1 for a figure label, 0 for unlabelled text."""
    kind = caption_label_kind(text)
    if kind == "table":
        return 2
    if kind == "figure":
        return 1
    return 0


def nearest_text(blocks: list[dict[str, Any]], index: int, step: int) -> str | None:
    """First non-empty text block in one direction.

    Images, equations, tables and emptied blocks (see
    `stitch_split_paragraphs`) are skipped.  The search stops at the section
    boundary, which is the end of `blocks`.
    """
    position = index + step
    while 0 <= position < len(blocks):
        block = blocks[position]
        if block.get("type") == "text":
            text = (block.get("content") or "").strip()
            if text:
                return text
        position += step
    return None


def _text_position(
    blocks: list[dict[str, Any]], index: int, step: int
) -> int | None:
    """Index of the first non-empty text block in one direction."""
    position = index + step
    while 0 <= position < len(blocks):
        block = blocks[position]
        if block.get("type") == "text" and (block.get("content") or "").strip():
            return position
        position += step
    return None


def _paragraph_position(
    blocks: list[dict[str, Any]], index: int, step: int
) -> int | None:
    """Nearest prose block, skipping caption labels on the way."""
    position = _text_position(blocks, index, step)
    while position is not None and caption_label_kind(
        blocks[position].get("content") or ""
    ):
        position = _text_position(blocks, position, step)
    return position


def stitch_split_paragraphs(tree: dict[str, Any]) -> None:
    """Reattach a paragraph fragment that MinerU printed after a float.

    MinerU sometimes emits a table in the middle of a sentence: the text before
    the table (or before its caption) ends without sentence punctuation, and
    the text after it starts with a lowercase letter or a digit.  The table and
    its caption stay where they are; the fragment is appended to the preceding
    paragraph and its own block is emptied rather than removed, so every block
    index -- and every evidence path built from it -- stays unchanged.
    """
    for section in tree.get("sections") or []:
        blocks = section.get("blocks") or []
        for index, block in enumerate(blocks):
            if block.get("type") != "table":
                continue
            before = _paragraph_position(blocks, index, -1)
            after = _paragraph_position(blocks, index, +1)
            if before is None or after is None:
                continue
            head = (blocks[before].get("content") or "").strip()
            tail = (blocks[after].get("content") or "").strip()
            if not head or not tail or END_PUNCT_RE.search(head):
                continue
            if not (tail[0].islower() or tail[0].isdigit()):
                continue
            blocks[before]["content"] = f"{head} {tail}"
            blocks[after]["content"] = ""
            blocks[after]["merged_into"] = before


def attach_caption_candidates(tree: dict[str, Any]) -> None:
    """Give every table up to two caption candidates from its own section.

    The table is the starting point, never the caption: the nearest text above
    and below are taken without deciding which of them is the caption.  They
    are ranked Table > Figure > plain; the higher rank wins, and a tie keeps
    both in document order so the extraction stage can choose using the table
    itself.  Two copies of the same text are one candidate, not a tie.
    """
    for section in tree.get("sections") or []:
        blocks = section.get("blocks") or []
        if not any(block.get("type") == "table" for block in blocks):
            continue
        for index, block in enumerate(blocks):
            if block.get("type") != "table":
                continue
            candidates = [
                text
                for text in (
                    nearest_text(blocks, index, -1),
                    nearest_text(blocks, index, +1),
                )
                if text
            ]
            if not candidates:
                block["caption"] = []
                continue
            best = max(caption_rank(text) for text in candidates)
            winners = [text for text in candidates if caption_rank(text) == best]
            if len(winners) == 2 and winners[0] == winners[1]:
                winners = winners[:1]
            block["caption"] = winners


def build(input_path: Path, stitch: bool = True) -> dict[str, Any]:
    with input_path.open("r", encoding="utf-8-sig") as fh:
        lines = fh.readlines()
    return ContentTreeBuilder().parse(lines, stitch=stitch)


def summarize(tree: dict[str, Any], output_path: Path) -> str:
    counts: dict[str, int] = {}
    for section in tree["sections"]:
        for block in section["blocks"]:
            counts[block["type"]] = counts.get(block["type"], 0) + 1
    size = output_path.stat().st_size if output_path.exists() else 0
    detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return (
        f"title    : {tree['title']!r}\n"
        f"sections : {len(tree['sections'])}\n"
        f"blocks   : {sum(counts.values())} ({detail})\n"
        f"output   : {output_path} ({size / 1024 / 1024:.2f} MB)"
    )


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "input",
        type=Path,
        help="MinerU Markdown file to parse",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=root / "content_tree.json",
        help="destination JSON file",
    )
    parser.add_argument(
        "--no-stitch",
        action="store_true",
        help="do not reattach a paragraph fragment that MinerU printed after a "
             "table (default: stitch it back onto the paragraph before it)",
    )
    args = parser.parse_args(argv)

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    tree = build(args.input, stitch=not args.no_stitch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(tree, fh, ensure_ascii=False, indent=2)

    print(summarize(tree, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
