#!/usr/bin/env python3
"""One-shot extraction pipeline for a MinerU content tree.

Input:  content_tree.json produced by build_content_tree.py
        {"title": "...", "sections": [{"sec_title": "...", "blocks": [...]}]}

Output: the rows are assembled in memory and printed as a reviewable JSON
        preview; with --out-dir they are also written to JSON files.  With
        --write-db the paper, its experiments, claims and text chunks are
        inserted into PostgreSQL in a single transaction, keyed by the
        paper_id returned by the paper insert.

One traversal, several extractions:

1. paper + experiments -- one isolated LLM call per table (one or two caption
   candidates: the nearest text above and below the table), the special-rules
   report, and the two Python-side blank-cell repairs (fill_missing_values,
   fill_inherited_metrics).

2. text blocks -- every `type == "text"` block outside References-like
   sections is collected, batched 5-10 blocks per call, and sent to the model
   exactly once per batch.  That single call does two jobs per block: it labels
   the block's technical content (chunk_types, from the label vocabulary) and
   decides whether the block states a claim (contribution, limitation,
   assumption, position, plan).  The Preamble (title, authors, affiliations,
   licence) is skipped as front matter unless --include-preamble is given.

The chunk-type vocabulary is not hard-coded in the prompt: it lives in
chunk_types_vocab.json beside this script (--vocab overrides the path) and is
created from the built-in standard labels when the file is absent.  Every batch
prompt carries the vocabulary as it stands, so the model reuses existing labels
instead of coining near-synonyms.  A label the model returns is resolved in
three steps: an exact vocabulary word is used as is; a known synonym, a plural
or the same words in another order is folded onto the vocabulary word it
belongs to; anything else is a genuinely new label and is appended to the file,
so the next run already knows it.  A label that is not English lowercase with
underscores is rejected rather than stored.

3. equations -- every `type == "equation"` block takes a Python-side bypass:
   its `content` is copied verbatim (the raw LaTeX, never re-typed by the
   model), its `sec_title` and `evidence_path` are read from the tree, and it
   is forced to `chunk_types = ["formula_latex"]`.  No model call is made for
   it and no claim is read out of it.  The row then joins the ordinary text
   chunks for embedding and storage, so the two travel the same path from
   there on.  The section rules match the text stage (References-like sections
   and the Preamble are skipped); `--min-chars` deliberately does not apply,
   since a formula is short by nature.

4. assembly -- claims and chunks are collected into two in-memory lists.  A
   block that states a claim lands in both lists; a block without a claim is
   still a text chunk, and an equation is always a chunk.

5. embedding -- the contents of both lists are embedded in one pass with
   qwen3.7-text-embedding-flash (1024-d) and the vectors are bound back onto
   the rows they came from.  Every row keeps its own vector: batching happens
   at the API level, never by concatenating blocks.

6. storage -- with --write-db the paper is inserted first, its `id` is passed
   to every child row, and the whole import commits or rolls back as one.
   Nothing is written without that flag.

With --resume the import becomes incremental.  The rows the database already
holds for this paper are read back first, and every table and text block whose
`evidence_path` is among them is skipped before any API call is made, so a run
that died on a network fault restarts without paying for the work it already
did.  The existing paper row is reused instead of deleted and only the missing
rows are inserted.  --replace wins over --resume: it clears the paper and
extracts everything again.

With --scan the same pipeline runs over a whole directory instead of one file:
every `parsed/<paper>/content_tree.json` under --scan-dir (default: the
parsed/ directory beside this script) is picked up and processed in turn, so a
front-end pipeline can point the extractor at a directory rather than naming
each paper.  Deduplication comes first and costs nothing: the title inside each
content tree is looked up in the `papers` table -- both in its `title` column
and in the `content_tree` stored with it -- and a paper that is already there
is skipped with `SKIP: 论文已存在` before any API call is made.  The remaining
trees then go through the ordinary pipeline one at a time, each with its own
transaction and its own database connection.  A paper that fails does not stop
the batch: the failure is logged and the scan moves on, so one bad tree cannot
take a scheduled import down with it.  The scan exits 0 when every tree was
imported or skipped and 1 when one or more of them failed.  A missing or empty
scan directory is not an error either -- `未找到需要处理的新论文` is printed and
the run exits 0 -- so an empty directory cannot fail the job that called it.
--dry-run keeps its meaning and needs no database: the dedup check is skipped
and every tree found is previewed.

The block text stored for a chunk is always the text from the content tree,
never the model's echo of it: the model is asked to return `content` verbatim
so the answer stays self-describing, but a paraphrase or a truncation must not
reach the database.  Mismatches are counted and reported.

Both the chat calls and the embedding calls go through the official dashscope
SDK, but against two different services.  Chat uses
`dashscope.aigc.chat_completion.Completions`, the SDK's compatible-mode entry
point, with `base_compatible_api_url` pointed at the OpenAI-compatible host
that serves the chat model.  Embeddings go to DashScope, which serves
qwen3.7-text-embedding-flash and the chat host does not.  Every call carries an
explicit request timeout and is retried on transport errors and on the
retryable HTTP statuses.

Every answer is parsed strictly first; only when that fails is json_repair
given the raw text, so a well-formed answer is never reinterpreted.  LaTeX is
the usual reason the strict parser rejects one ("\alpha" is not a legal JSON
escape), and a repaired answer is logged as a warning rather than accepted
silently.  The packed prompts also carry an explicit escape rule, and the
table prompt carries the units, win-rate and cross-domain metric rules that
the columns of real papers need; the Python side backs those up with
`parse_measured_value`, which recovers 1200 from "1.2K steps" and files the
unit away in `domain_specific`, and with the win-rate metric label that makes
RLHF tables comparable across papers.

A call that fails every retry costs its batch and nothing else: the blocks of
that batch are dropped, never stored under a placeholder label and never
embedded.  A block the model answers without usable labels is dropped the same
way.  A table whose call fails is skipped and reported while the rest of the
paper is still extracted.

If *every* call of a stage fails -- all tables, or all text batches -- the run
aborts with exit code 3 rather than preparing an empty import.  An empty
experiments list is otherwise indistinguishable from a paper that genuinely
reports no experiments, and chunks full of placeholder labels are worse than
no chunks at all.  A paper that has no table at all is not that case: its
experiments stage returns 0 rows without a single call and the run continues.

Exit codes:
    0  the run completed (and, with --write-db, committed).  With --scan: every
       tree was imported or skipped, or there was nothing to process
    1  fatal error (database failure, or a stage failed after starting).  With
       --scan: one or more of the trees failed; the others still ran
    2  missing dependency, unreadable input or bad arguments
    3  the model API was unusable: every call of a stage failed

Usage:
    python extract_pipeline.py content_tree.json
    python extract_pipeline.py content_tree.json --stages paper experiments
    python extract_pipeline.py content_tree.json --dry-run
    python extract_pipeline.py content_tree.json --out-dir extracted_pipeline
    python extract_pipeline.py content_tree.json --write-db
    python extract_pipeline.py content_tree.json --write-db --replace
    python extract_pipeline.py content_tree.json --write-db --resume
    python extract_pipeline.py content_tree.json --vocab my_chunk_types.json
    python extract_pipeline.py --scan --write-db
    python extract_pipeline.py --scan --write-db --scan-dir parsed
    python extract_pipeline.py --scan --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

from table_rows import Ledger, classify_table, normalise as normalise_row

from qgent.llm_cache import ResponseCache, cache_key
from qgent.retry import delay_for, retry_after_seconds

# Imported separately so that a missing optional package cannot mask the
# others: a print-only run needs neither psycopg2 nor numpy, and --no-embed
# skips only the embedding calls.  main() reports whichever ones the chosen
# flags require.
try:
    import dashscope
    from dashscope.aigc.chat_completion import Completions
except ImportError:
    dashscope = None  # type: ignore[assignment]
    Completions = None  # type: ignore[assignment]

try:
    import json_repair
except ImportError:
    json_repair = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import psycopg2
    from psycopg2.extras import Json, execute_values
except ImportError:
    psycopg2 = None  # type: ignore[assignment]
    Json = None  # type: ignore[assignment]
    execute_values = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from psycopg2.extensions import connection as PgConnection
else:
    PgConnection = Any


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from the .env beside this script.

    Real environment variables win, so an exported DASHSCOPE_API_KEY is never
    overridden by a stale .env entry.
    """
    env_path = Path(__file__).with_name(".env")
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and value:
            os.environ.setdefault(key, value)


_load_dotenv()


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_BASE_URL = "https://cp.compshare.cn/v1"
DEFAULT_MODEL = "glm-5.2"
DEFAULT_EMBEDDING_MODEL = "qwen3.7-text-embedding-flash"
DEFAULT_DIMENSION = 1024
# Ten minutes per request: a long table or a large text batch can legitimately
# take a while, and it is cheaper to wait than to re-send the whole batch.
DEFAULT_TIMEOUT = 600.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_TOKENS = 8_192
DEFAULT_MAX_CHARS = 14_000
DEFAULT_TEXT_MAX_CHARS = 6_000
DEFAULT_TEXT_BATCH_SIZE = 5
DEFAULT_MIN_TEXT_CHARS = 20
DEFAULT_LLM_SLEEP = 0.5
# LLM calls to keep in flight within one paper. The global
# LLM_REQUESTS_PER_MINUTE budget is still enforced per call, so this only
# affects how much wall-clock time the waiting overlaps.
DEFAULT_CALL_CONCURRENCY = 4
MAX_CALL_CONCURRENCY = 16
DEFAULT_EMBED_BATCH_SIZE = 10
EMBED_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.5
DEFAULT_EMBED_MAX_CHARS = 8_000
DEFAULT_PRINT_ROWS = 5
CONTEXT_MAX_CHARS = 1_200

# A caption label is a label followed by punctuation, the end of the line, or
# nothing that reads as a word: "Table 2 shows ..." is prose about a table,
# while "Table 2.", "Table 2:", "Table 2," and a bare "Table 2" are labels.
# The check runs after the match because an optional sub-label ("Table 2(a)")
# would otherwise let a backtracking regex accept the following word.
CAPTION_LABEL_RE = re.compile(
    r"^(?P<kind>Table|表|Fig(?:ure)?s?\.?|图)\s*\d+(?:[.\-]\d+)*[A-Za-z]?"
    r"\s*(?:\([A-Za-z0-9]+\))?",
    re.IGNORECASE,
)
# The label's number must be followed by a separator or the end of the text:
# "Fig. 11" (the dot belongs to "Fig."), not the character after "Fig".
# A following parenthesis is prose -- "Fig. 11 (in Appendix C) shows ...".
CAPTION_SEPARATORS = frozenset(".:：")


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

# No password here: DATABASE_URL (from the environment or .env) is used when
# set, and libpq's PG* variables cover everything else.
DEFAULT_DSN = "postgresql://qgent@localhost:5432/qgent_db"

DOMAINS = ["NLP", "CV", "Multimodal", "RL", "AI4Science", "ML"]

DOMAIN_ALIASES = {
    "natural language processing": "NLP",
    "language modeling": "NLP",
    "computer vision": "CV",
    "image": "CV",
    "multi-modal": "Multimodal",
    "reinforcement learning": "RL",
    "ai for science": "AI4Science",
    "machine learning": "ML",
    "deep learning": "ML",
}

# "plan" is an addition to the claim types already stored by init.sql; the
# `claims.claim_type` CHECK constraint still lists only the original four and
# must be widened before a plan claim can be imported.
CLAIM_TYPES = ("contribution", "limitation", "assumption", "position", "plan")

# The chunk-type vocabulary is not fixed here: it lives in VOCAB_FILE_NAME
# beside this script (--vocab overrides the path), and the model is shown the
# vocabulary that is in the file at the time of the call.  A label outside it
# is accepted only when no vocabulary word covers the content, and it is then
# appended to the file so the next run reuses it instead of coining another
# near-synonym.  These seeds are what the file is created from on first run,
# and what the pipeline falls back to if the file is missing or unreadable.
VOCAB_FILE_NAME = "chunk_types_vocab.json"

# Equation blocks never reach the model: their raw LaTeX is copied out in
# Python and filed under this one fixed label, which is therefore not part of
# the vocabulary the model gets to choose from.
FORMULA_CHUNK_TYPE = "formula_latex"

SEED_CHUNK_TYPES = (
    "implementation_detail",
    "experiment_setup",
    "experiment_result",
    "formula_context",
    "related_work",
    "source_code",
    "evaluation_metric",
    "model_proposal",
)

# Near-misses the vocabulary must absorb instead of storing as new labels.
# The JSON file carries its own copy of this table, which wins where the two
# disagree; these seeds are only the fallback and the source of the file.
SEED_CHUNK_TYPE_ALIASES = {
    # experiment_result
    "experiment_results": "experiment_result",
    "experimental_result": "experiment_result",
    "experimental_results": "experiment_result",
    "results": "experiment_result",
    "result": "experiment_result",
    "result_analysis": "experiment_result",
    "experimental_finding": "experiment_result",
    "experimental_findings": "experiment_result",
    "finding": "experiment_result",
    "findings": "experiment_result",
    # experiment_setup
    "experiments": "experiment_setup",
    "experimental_setup": "experiment_setup",
    "experiment_settings": "experiment_setup",
    "experiment_configuration": "experiment_setup",
    "experimental_settings": "experiment_setup",
    "training_setup": "experiment_setup",
    # implementation_detail
    "implementation_details": "implementation_detail",
    "implementation": "implementation_detail",
    "implementation_notes": "implementation_detail",
    "technical_detail": "implementation_detail",
    "technical_details": "implementation_detail",
    # model_proposal
    "model_proposals": "model_proposal",
    "model_introduction": "model_proposal",
    "model_motivation": "model_proposal",
    "model_description": "model_proposal",
    "model_architecture": "model_proposal",
    "method_proposal": "model_proposal",
    "proposed_model": "model_proposal",
    "proposed_method": "model_proposal",
    "proposed_approach": "model_proposal",
    "architecture_proposal": "model_proposal",
    # formula_context
    "formula": "formula_context",
    "formulas": "formula_context",
    "equation": "formula_context",
    "equations": "formula_context",
    "math": "formula_context",
    "mathematical_formulation": "formula_context",
    # related_work
    "related_works": "related_work",
    "prior_work": "related_work",
    "background": "related_work",
    "literature_review": "related_work",
    "related_literature": "related_work",
    # source_code
    "code": "source_code",
    "source_codes": "source_code",
    "code_snippet": "source_code",
    "pseudocode": "source_code",
    "implementation_code": "source_code",
    "code_link": "source_code",
    "code_links": "source_code",
    "code_repository": "source_code",
    # evaluation_metric
    "metrics": "evaluation_metric",
    "metric": "evaluation_metric",
    "evaluation_metrics": "evaluation_metric",
    "evaluation": "evaluation_metric",
    "evaluation_measure": "evaluation_metric",
    "performance_metric": "evaluation_metric",
    "performance_metrics": "evaluation_metric",
}

CLAIM_TYPE_SYNONYMS = {
    # contribution
    "contributions": "contribution",
    "main_contribution": "contribution",
    "core_contribution": "contribution",
    "key_contribution": "contribution",
    "novelty": "contribution",
    "innovation": "contribution",
    "achievement": "contribution",
    "贡献": "contribution",
    "主要贡献": "contribution",
    # limitation
    "limitations": "limitation",
    "weakness": "limitation",
    "weaknesses": "limitation",
    "drawback": "limitation",
    "shortcoming": "limitation",
    "future_work_as_limitation": "limitation",
    "局限": "limitation",
    "局限性": "limitation",
    "不足": "limitation",
    # assumption
    "assumptions": "assumption",
    "premise": "assumption",
    "hypothesis": "assumption",
    "prerequisite": "assumption",
    "假设": "assumption",
    "前提": "assumption",
    # position
    "positions": "position",
    "stance": "position",
    "argument": "position",
    "opinion": "position",
    "viewpoint": "position",
    "claim_of_position": "position",
    "立场": "position",
    "观点": "position",
    # plan
    "plans": "plan",
    "future_work": "plan",
    "future_works": "plan",
    "future_plan": "plan",
    "future_direction": "plan",
    "next_steps": "plan",
    "roadmap": "plan",
    "计划": "plan",
    "未来工作": "plan",
    "后续工作": "plan",
}

# Last-resort classification when the model names a claim but no usable
# type.  Checked in this order: "future work" is a plan, not a limitation.
CLAIM_TYPE_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "plan",
        re.compile(
            r"\bwe (?:will|plan to|intend to)\b|\bin (?:the )?future work\b|"
            r"\bfuture (?:work|direction|research)\b|\bnext steps?\b|"
            r"计划|未来工作|后续工作",
            re.IGNORECASE,
        ),
    ),
    (
        "limitation",
        re.compile(
            r"\blimitation|\bdrawback|\bweakness|\bdoes not\b|\bcannot\b|"
            r"\bfails? to\b|\bonly (?:considers?|handles?|evaluates?)\b|"
            r"局限|不足|未能",
            re.IGNORECASE,
        ),
    ),
    (
        "assumption",
        re.compile(
            r"\bwe assume\b|\bassum(?:e|es|ption|ing)\b|\bwe take .* as given\b|"
            r"\bpremise\b|\bpresuppos|\bhypothes(?:is|es|ize)\b|假设|前提",
            re.IGNORECASE,
        ),
    ),
    (
        "position",
        re.compile(
            r"\bwe (?:argue|believe|conjecture|contend|maintain)\b|"
            r"\bin our (?:view|opinion)\b|\bwe hold that\b|立场|观点|认为",
            re.IGNORECASE,
        ),
    ),
    (
        "contribution",
        re.compile(
            r"\bwe (?:propose|introduce|present|develop|design|show that)\b|"
            r"\bour (?:main )?contribution|\bthis paper (?:proposes|presents)\b|"
            r"\bnovel\b|本文提出|贡献",
            re.IGNORECASE,
        ),
    ),
)

CLAIM_TYPE_KEY_ALIASES = ("claim_type", "type", "kind", "category", "label", "claim")
CLAIM_CONTENT_KEY_ALIASES = ("content", "claim", "text", "quote", "statement", "summary")
BLOCK_ID_KEY_ALIASES = ("block_index", "id", "index", "idx", "block_id", "block")
CHUNK_TYPE_KEY_ALIASES = ("chunk_types", "chunk_type", "types", "type", "tags", "labels")

REFERENCE_SECTION_RE = re.compile(
    r"^\s*(?:\d+\.?\s*)?(references|bibliography|acknowledg)", re.IGNORECASE
)
BOILERPLATE_RE = re.compile(
    r"^\s*(?:\*\*)?(acknowledg|author contributions|conflict of interest|"
    r"funding|data availability|code availability)",
    re.IGNORECASE,
)
# MinerU puts the title, authors, affiliations and licence in this section.
PREAMBLE_TITLE = "Preamble"

FENCE_OPEN_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*")
FENCE_CLOSE_RE = re.compile(r"\s*```\s*$")
# A second line of defence in case a data URI ends up inside a text block.
DATA_URI_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]+")#匹配base64编码的图片数据URI
#形式eg：data:image/jpeg;base64,/9j/4AAQSkZJRg...
# Table row self-check.  A model that silently merges same-named rows produces a
# plausible-looking but incomplete result, so the record count is compared with
# the number of rows the table itself prints.  This only ever warns.
HTML_ROW_RE = re.compile(r"<tr\b", re.IGNORECASE)
HTML_ROW_BLOCK_RE = re.compile(r"<tr\b.*?</tr>", re.IGNORECASE | re.DOTALL)
MD_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
# Tables of pure theory ("Complexity per Layer", "O(n^2)") legitimately yield no
# records, so an empty answer there is not evidence of lost rows.
THEORETICAL_TABLE_RE = re.compile(r"\bcomplexity\b|O\s*\(\s*[nN1][\s\)\^]", re.IGNORECASE)

# The loss reasons that describe a table which *did* reach the database but not
# in full.  They are the ones a later run has to read again, because no query
# over the stored rows can tell that a table is missing half of itself: see
# `ResumeState.partial_paths`.
PARTIAL_TABLE_REASONS = frozenset(
    {
        "rows_unusable",
        "rows_lost",
        "values_lost",
        "identity_missing",
        "row_conflict",
        "unverified_partial",
    }
)

# How many times one unit may be read before the pipeline stops trying.  A unit
# the model cannot answer for (a table it keeps under-reporting, a block it
# refuses to label) fails identically on every retry, and each retry costs a
# call: without a ceiling, `--resume` would pay for the same failure forever and
# nothing would say so.  Two reads are the import and one repair.
MAX_UNIT_ATTEMPTS = 2

# A table the model calls empty while it prints at least this many rows is worth
# a second look.  Sample dumps and checklists are legitimately empty, so this
# only ever logs -- it never changes a verdict.
SUSPICIOUS_EMPTY_ROWS = 10

INHERIT_BLANK_RE = re.compile(
    r"inherit|identical to (?:those of )?(?:the )?base|same as (?:the )?base|"
    r"default (?:value|configuration|setting)|unlisted values?|"
    r"继承|沿用|与\s*base\s*(?:模型)?\s*一致|未列出|默认(?:值|配置|参数)",
    re.IGNORECASE,
)
NOT_MEANINGFUL_BLANK_RE = re.compile(
    r"not\s+(?:reported|tested|applicable|available|measured)|"
    r"no\s+(?:special|explicit)|n/?a\b|"
    r"未测试|未报告|未说明|无特殊|不适用|没有说明",
    re.IGNORECASE,
)

LOG = logging.getLogger("pipeline")


def configure_stdio() -> None:
    """Windows consoles default to GBK; paper text and model output are not."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# Content-tree traversal
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)#不可变数据类（frozen dataclass），用于结构化地存储文档中的表格和文本块，同时附带定位信息
class TableUnit:
    """One table and the caption candidates allowed to travel with it."""

    sec_title: str
    block_index: int
    captions: tuple[str, ...]
    table: str

    @property#只读属性 直接访问
    def evidence_path(self) -> str:
        return f"Section: {self.sec_title}, Block Index: {self.block_index}"


@dataclass(frozen=True)
class TextBlock:
    """One prose block, keeping its position so the evidence path matches."""

    sec_title: str
    block_index: int
    content: str

    @property
    def evidence_path(self) -> str:
        return f"Section: {self.sec_title}, Block Index: {self.block_index}"


@dataclass
class Stats:
    dropped: int = 0
    deduped: int = 0
    invalid_rows: int = 0
    identity_missing: int = 0
    row_conflicts: int = 0
    failed_tables: int = 0
    empty_tables: int = 0
    filled_rows: int = 0
    inherited_metric_rows: int = 0
    skipped_resume: int = 0
    row_warnings: int = 0
    # Tables the last report called incomplete, read again on this run.
    reread: int = 0
    # Units left alone because they have been read as often as they may be.
    exhausted: int = 0
    # Empty answers worth a second look, for the log only.
    suspicious_empty: int = 0
    # Tables the model read and answered with no records at all.  Recorded
    # because the count heuristic cannot reproduce that verdict, and without it
    # a later audit would report each of them as a gap the run had already
    # looked at and dismissed.
    empty_paths: list[str] = field(default_factory=list)
    # Table units that produced no usable rows for a reason the stage can name.
    # Separate from `empty_tables`, which counts tables the model read and found
    # nothing in -- see `unit_loss`.
    lost: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TextStats:
    blocks: int = 0
    skipped_preamble: int = 0
    skipped_boilerplate: int = 0
    skipped_caption: int = 0
    skipped_short: int = 0
    skipped_resume: int = 0
    equations: int = 0
    equations_skipped_resume: int = 0
    batches: int = 0
    failed_batches: int = 0
    blocks_lost_to_failed_batches: int = 0
    unanswered_blocks: int = 0
    unlabeled_blocks: int = 0
    content_mismatches: int = 0
    claims: int = 0
    dropped_claims: int = 0
    duplicate_claims: int = 0
    stray_elements: int = 0
    # Blocks left alone because they have been read as often as they may be.
    exhausted: int = 0
    # Prose blocks that were prepared and then not stored, one entry each.
    lost: list[dict[str, Any]] = field(default_factory=list)


def unit_loss(kind: str, evidence_path: str, reason: str, detail: str = "") -> dict[str, Any]:
    """One prepared unit that did not reach the database, and why.

    `reason` is a fixed word so callers can group without parsing prose:
    tables use call_failed / rows_unusable / rows_lost, prose blocks use
    batch_failed / unanswered / unlabeled.  `detail` carries the human sentence
    -- a count, an API error -- and is never used for control flow.
    """
    return {"kind": kind, "evidence_path": evidence_path, "reason": reason, "detail": detail}


@dataclass
class ResumeState:
    """What the database already holds for the paper being extracted.

    Built from the rows of every paper sharing this title and handed to the
    experiments and text stages, which drop the work items they already cover.
    The two sets are kept apart because they are written by different stages:
    `text_paths` comes from claims and text_chunks, `experiment_paths` from
    experiments.  A block index is unique within a section, so no table and no
    text block can ever share an evidence path.

    `previous_lost` is the last run's own report, carried along because the
    rows alone cannot describe every kind of gap: a table that stored *some* of
    its rows looks exactly like a complete one to `experiment_paths`.  Only the
    report says otherwise, and only the report can tell this run to read that
    table again -- see `partial_paths`.
    """

    paper_ids: list[int]
    text_paths: set[str]
    experiment_paths: set[str]
    previous_lost: list[dict[str, Any]] = field(default_factory=list)
    # Tables a previous run read and answered with no records at all.  An audit
    # has no model call, so it cannot reach that verdict -- but it can stop
    # from contradicting one.
    previous_empty: list[str] = field(default_factory=list)
    # The stored spelling of the title, when this run's spelling did not match
    # it exactly.  The write path has to look the paper up by the spelling that
    # is actually on the row, or it would insert a second one.
    matched_title: str | None = None

    @property
    def paper_id(self) -> int | None:
        return self.paper_ids[0] if self.paper_ids else None

    @property
    def partial_paths(self) -> set[str]:
        """Tables the last run read and could not store completely.

        These are the units that are present *and* wrong: they have rows, so
        every path-based check considers them done, and only a fresh read of
        the table can tell what is missing.  Re-reading one means its new rows
        must replace the old ones, not join them.
        """
        return {
            str(entry.get("evidence_path"))
            for entry in self.previous_lost
            if entry.get("reason") in PARTIAL_TABLE_REASONS
        }

    @property
    def exhausted_paths(self) -> set[str]:
        """Units that have already been read as often as they are allowed.

        Every loss entry carries how many times a run has prepared it.  Past
        the ceiling the unit is left alone: repeating the read buys the same
        answer at the price of another call.  It stays in the report, so the
        gap is still visible -- it just stops being retried, and the log says
        which units those are.
        """
        return {
            str(entry.get("evidence_path"))
            for entry in self.previous_lost
            if int(entry.get("attempts") or 0) >= MAX_UNIT_ATTEMPTS
        }


def load_content_tree(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("sections"), list):
        raise ValueError(
            f"{path} is not a content tree: expected a dict with a 'sections' list"
        )
    return data


def block_content(block: dict[str, Any]) -> str:
    """Return a block's content with any inline base64 data URI scrubbed."""
    content = block.get("content")
    if content is None:
        content = ""
    elif not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)#变成json字符串，非ASCII不转义
    return (
        DATA_URI_RE.sub("[IMAGE DATA REMOVED]", content)
        .strip()
        .replace("\x00", "")  # PostgreSQL JSONB rejects NUL
    )
#原始：这是一张图片 data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE=
#替换后：这是一张图片 [IMAGE DATA REMOVED]


def caption_kind(text: str) -> str:
    """Classify one caption candidate: table_caption, figure_caption or plain_text."""
    kind = caption_label_kind(text)
    if kind == "table":
        return "table_caption"
    if kind == "figure":
        return "figure_caption"
    return "plain_text"


def caption_texts(block: dict[str, Any]) -> tuple[str, ...]:
    """The caption candidates stored on a block, accepting the old string form."""
    raw = block.get("caption")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return ()
    return tuple(
        text.strip() for text in raw if isinstance(text, str) and text.strip()
    )


def block_text(block: dict[str, Any]) -> str:
    """Return model-ready text for a prose block, or "" when it must be skipped."""
    if block.get("type") == "image":
        return ""

    content = block_content(block)
    captions = caption_texts(block)

    if block.get("type") == "table":
        if not captions:
            return content
        labelled = "\n".join(
            f"[C{position}] {text}" for position, text in enumerate(captions, 1)
        )
        return f"CAPTION CANDIDATES:\n{labelled}\n\n{content}"
    if captions:
        return f"{content}\n\nCaption: {'; '.join(captions)}".strip()
    return content


def build_table_units(tree: dict[str, Any]) -> list[TableUnit]:
    """Collect every table block; prose blocks are deliberately ignored."""
    units: list[TableUnit] = []
    for section in tree["sections"]:
        title = section.get("sec_title") or ""
        if REFERENCE_SECTION_RE.search(title):
            continue#参考文献、致谢等，跳过该section
        blocks = section.get("blocks") or []
        for index, block in enumerate(blocks):#enumerate为每个元素生成一个索引-元素对（tuple）
            if block.get("type") != "table":
                continue
            table = block_content(block)
            if not table:
                continue
            units.append(
                TableUnit(
                    sec_title=title,
                    block_index=index,
                    captions=caption_texts(block),
                    table=table,
                )
            )
    return units


def build_text_blocks(
    tree: dict[str, Any],
    min_chars: int,
    include_preamble: bool,
    stats: TextStats,
) -> list[TextBlock]:
    """Collect every prose block worth labelling.

    `block_index` counts all blocks in the section, tables and images included,
    so it matches the evidence paths used by the table stage.  Sections whose
    title mentions references, a bibliography or acknowledgements are skipped
    entirely, and so are individual boilerplate blocks (funding, data
    availability, ...), which carry neither technical content nor claims.  The
    Preamble (title, authors, affiliations, licence) is front matter and is
    skipped unless --include-preamble is given; the metadata stage reads it
    separately for the author list.  Caption lines stay in the text stream for
    the table stage but are not prose, so a numbered caption label, or a text
    that is one of a table's caption candidates, is skipped here.
    """
    blocks_out: list[TextBlock] = []
    # Caption lines stay in the text stream so the table stage can see them,
    # but they are not prose: labelling them would put the same text in both
    # experiments and text_chunks.  Both a numbered label and an exact copy of
    # a table's unlabelled candidate are skipped.
    caption_set: set[str] = set()
    for section in tree["sections"]:
        if not isinstance(section, dict):
            continue
        for block in section.get("blocks") or []:
            if isinstance(block, dict) and block.get("type") == "table":
                caption_set.update(caption_texts(block))
    for section in tree["sections"]:
        if not isinstance(section, dict):
            continue
        title = section.get("sec_title") or ""
        if REFERENCE_SECTION_RE.search(title):
            continue
        if not include_preamble and title.strip() == PREAMBLE_TITLE:
            stats.skipped_preamble += 1
            continue
        for index, block in enumerate(section.get("blocks") or []):
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block_content(block)
            if not text:
                continue
            if caption_label_kind(text):
                stats.skipped_caption += 1
                continue
            if text.strip() in caption_set:
                stats.skipped_caption += 1
                continue
            if BOILERPLATE_RE.search(text):
                stats.skipped_boilerplate += 1
                continue
            if len(text) < min_chars:
                stats.skipped_short += 1
                continue
            blocks_out.append(TextBlock(title, index, text))
    return blocks_out


def build_equation_blocks(
    tree: dict[str, Any], include_preamble: bool, stats: TextStats
) -> list[TextBlock]:
    """Collect every equation block, bypassing the model entirely.

    An equation's `content` is already LaTeX, so re-typing it through a chat
    call could only corrupt it: the block is copied out in Python and forced to
    the `formula_latex` label.  The section rules are the text stage's (a
    References-like section and the Preamble are skipped), but `--min-chars` is
    not applied -- a formula is short by nature and is not less worth keeping
    for it.  Returned as TextBlocks, which is all the embedding and insert
    paths need; no claim is ever read out of one.
    """
    blocks_out: list[TextBlock] = []
    for section in tree["sections"]:
        if not isinstance(section, dict):
            continue
        title = section.get("sec_title") or ""
        if REFERENCE_SECTION_RE.search(title):
            continue
        if not include_preamble and title.strip() == PREAMBLE_TITLE:
            continue
        for index, block in enumerate(section.get("blocks") or []):
            if not isinstance(block, dict) or block.get("type") != "equation":
                continue
            content = block_content(block)
            if not content:
                continue
            blocks_out.append(TextBlock(title, index, content))
    stats.equations = len(blocks_out)
    return blocks_out


def equation_chunk(block: TextBlock) -> dict[str, Any]:
    """The insert row for one equation: raw LaTeX under the fixed label."""
    return {
        "sec_title": block.sec_title,
        "content": block.content,
        "evidence_path": block.evidence_path,
        "chunk_types": [FORMULA_CHUNK_TYPE],
    }


def section_text(tree: dict[str, Any], title_re: re.Pattern[str]) -> str:
    parts: list[str] = []
    for section in tree["sections"]:
        title = section.get("sec_title") or ""
        if not title_re.search(title):
            continue
        for block in section.get("blocks") or []:
            if block.get("type") != "text":
                continue
            text = block_text(block)
            if text:
                parts.append(text)
        if parts:
            break
    return "\n\n".join(parts)


def front_matter_text(tree: dict[str, Any]) -> str:
    parts: list[str] = []
    for section in tree["sections"]:
        if section.get("sec_title") == "Preamble":
            for block in section.get("blocks") or []:
                if block.get("type") == "text":
                    text = block_text(block)
                    if text:
                        parts.append(text)
            break
    return "\n".join(parts)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    LOG.warning("Truncating a block from %d to %d characters", len(text), limit)
    return text[:limit] + "\n[TRUNCATED]"


# --------------------------------------------------------------------------- #
# LLM client
# --------------------------------------------------------------------------- #


class LLMError(RuntimeError):
    pass


class APIUnavailableError(RuntimeError):
    """The model API is unusable: every call of a stage failed.

    Raised instead of quietly emitting empty or placeholder rows, so a dead
    endpoint or an account problem stops the run rather than filling the
    database with junk.
    """


def _call_many(
    call: Callable[[int], Any], count: int, workers: int
) -> list[tuple[Any, Exception | None]]:
    """Run `call(i)` for every i in range(count), at most `workers` at once.

    Results keep the input order, so the sequential pass that follows is
    deterministic. Only `LLMError` is captured; anything else is a programming
    error and propagates. The global requests-per-minute budget and the usage
    ledger are enforced inside `call`, so concurrency here does not bypass
    them -- it only overlaps the waiting.
    """
    results: list[tuple[Any, Exception | None]] = []
    if workers <= 1 or count <= 1:
        for index in range(count):
            try:
                results.append((call(index), None))
            except LLMError as exc:
                results.append((None, exc))
        return results

    with ThreadPoolExecutor(max_workers=min(workers, count)) as pool:
        futures = [pool.submit(call, index) for index in range(count)]
        for future in futures:
            try:
                results.append((future.result(), None))
            except LLMError as exc:
                results.append((None, exc))
    return results


def _completion_text(response: Any) -> str | None:
    """Pull the assistant text out of a DashScope ChatCompletion response."""
    choices = getattr(response, "choices", None)
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, str) and content.strip():
        return content
    return None


def _chat_error(response: Any) -> str:
    """Render the error payload of a failed DashScope chat response."""
    error = getattr(response, "error", None)
    if isinstance(error, dict):
        return str(error.get("message") or error)[:300]
    if error:
        return str(error)[:300]
    return f"status_code={getattr(response, 'status_code', None)}"


class LLMClient:
    """Chat client built on the official DashScope SDK.

    Calls go through `Completions.create`, the SDK's OpenAI-compatible entry
    point, which is the route that serves the configured chat model.  The
    native `Generation.call` route is DashScope-specific and cannot reach a
    third-party host, so it is not used here.

    Retries and the per-request timeout are applied by this class; the SDK's
    own transport is not relied on for either.
    """

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float,
        max_retries: int,
        max_tokens: int,
        enable_thinking: bool | None = None,
        before_request: Callable[[], None] | None = None,
        on_usage: Callable[[Any], None] | None = None,
        cache: ResponseCache | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.before_request = before_request
        self.on_usage = on_usage
        self.cache = cache

        # The SDK resolves the compatible-mode endpoint from this module-level
        # global; there is no per-call override, so --base-url is applied here.
        if dashscope is not None and self.base_url:
            dashscope.base_compatible_api_url = self.base_url

    def complete(self, system: str, user: str) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "api_key": self.api_key,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "request_timeout": self.timeout,
        }
        # Hybrid-reasoning models accept this in the request body.  It is
        # only sent when the user explicitly chooses a mode.
        if self.enable_thinking is not None:
            kwargs["extra_body"] = {"enable_thinking": self.enable_thinking}

        entry_key: str | None = None
        if self.cache is not None:
            entry_key = cache_key(
                model=self.model,
                system=system,
                user=user,
                temperature=0.0,
                max_tokens=self.max_tokens,
                extra=kwargs.get("extra_body"),
            )
            hit = self.cache.get(entry_key)
            if hit is not None:
                LOG.debug("LLM cache hit %s", entry_key[:12])
                return hit

        if self.before_request is not None:
            self.before_request()

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            retry_after: float | None = None
            try:
                response = Completions.create(**kwargs)
            except Exception as exc:  # transport errors raised by the SDK
                last_error = exc
            else:
                status = getattr(response, "status_code", None)
                if status == 200:
                    content = _completion_text(response)
                    if content is not None:
                        if entry_key is not None and self.cache is not None:
                            self.cache.put(
                                entry_key, content, model=self.model
                            )
                        if self.on_usage is not None:
                            try:
                                self.on_usage(
                                    getattr(response, "usage", None)
                                )
                            except Exception as exc:
                                LOG.warning("could not record usage: %s", exc)
                        return content
                    last_error = LLMError("empty completion content")
                else:
                    error = LLMError(f"HTTP {status}: {_chat_error(response)}")
                    if status not in self.RETRY_STATUS:
                        raise error
                    retry_after = retry_after_seconds(
                        getattr(response, "headers", None)
                    )
                    last_error = error

            if attempt < self.max_retries:
                self._backoff(attempt, last_error, retry_after)

        raise LLMError(
            f"API call failed after {self.max_retries + 1} attempts: {last_error}"
        )

    @staticmethod
    def _backoff(
        attempt: int, error: Exception, retry_after: float | None = None
    ) -> None:
        delay = delay_for(attempt, cap=30.0, retry_after=retry_after)
        LOG.warning("API error (%s); retrying in %.1fs", error, delay)
        time.sleep(delay)

    def chat_json(
        self, system: str, user: str, expect: str, json_attempts: int = 2
    ) -> Any:
        """Call the model and parse its answer as JSON.

        ``expect`` is "object", "array" or "table".  "table" accepts both the
        full {records, special_rules_report} object and a bare record array.
        A malformed answer is retried once with a corrective suffix rather
        than failing the whole pipeline.
        """
        last_error: Exception | None = None
        for attempt in range(json_attempts):
            prompt = user
            if attempt:
                prompt += (
                    "\n\nIMPORTANT: your previous answer was not valid JSON. "
                    "Return ONLY the requested JSON value, without prose and "
                    "without Markdown code fences."
                )
            raw = self.complete(system, prompt)
            try:
                return parse_json_response(raw, expect)
            except LLMError as exc:
                last_error = exc
                LOG.warning("Invalid JSON from model (attempt %d): %s", attempt + 1, exc)
        raise LLMError(f"Model did not return valid JSON: {last_error}")


def strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrappers and a leading BOM."""
    cleaned = text.strip().lstrip(chr(0xFEFF))
    cleaned = FENCE_OPEN_RE.sub("", cleaned, count=1)
    cleaned = FENCE_CLOSE_RE.sub("", cleaned, count=1)
    return cleaned.strip()


def extract_json_span(text: str) -> str | None:
    """Return the first balanced JSON object/array, ignoring prose around it."""
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    stack: list[str] = []
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                return None
            expected = "[" if char == "]" else "{"
            if stack[-1] != expected:
                return None
            stack.pop()
            if not stack:
                return text[start : index + 1]
    return None


ARRAY_WRAPPER_KEYS = ("blocks", "results", "items", "data", "chunks", "texts")


def repair_json_response(raw: str) -> Any:
    """Last-resort parse of a model answer that json.loads rejected.

    LaTeX is what breaks the strict parser in practice: a model that emits
    "\\alpha" instead of "\\\\alpha" produces the JSON error `Invalid \\escape`,
    and one that emits a raw "\\frac" is read as a form feed.  json_repair
    handles both, plus truncation, trailing commas, unescaped quotes and prose
    around the payload.  It is only ever a fallback: a response the strict
    parser accepted is never re-parsed, so a well-formed answer cannot be
    reinterpreted by the repairer.

    Returns None when no JSON value could be recovered, and for a repair that
    yields a bare string: json_repair turns a refusal ("I cannot help") into
    "", which is not a value any stage can use.
    """
    if json_repair is None:
        return None
    try:
        value = json_repair.loads(raw, skip_json_loads=True)
    except Exception as exc:  # json_repair is best-effort by design
        LOG.warning("json_repair could not recover the answer: %s", exc)
        return None
    if value is None or isinstance(value, str):
        return None
    return value


def decode_json_candidate(value: Any, expect: str) -> Any:
    """Shape one parsed candidate into what the caller asked for.

    Returns ``value`` unchanged when it already fits, unwraps the common
    ``{"blocks": [...]}`` container, and raises LLMError when the shape cannot
    be reconciled -- which is a different failure from invalid JSON and must
    not trigger the repairer.
    """
    if expect == "array":
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for key in ARRAY_WRAPPER_KEYS:
                wrapped = value.get(key)
                if isinstance(wrapped, list):
                    return wrapped
            lists = [v for v in value.values() if isinstance(v, list)]
            if len(lists) == 1:
                return lists[0]
            # A single annotated block returned bare.
            if any(key in value for key in CHUNK_TYPE_KEY_ALIASES):
                return [value]
        raise LLMError(f"expected a JSON array, got {type(value).__name__}")

    if expect == "table":
        if isinstance(value, dict):
            return value
        if isinstance(value, list):
            # Tolerate a bare record array: the report is simply absent.
            return {"records": value, "special_rules_report": {}}
        raise LLMError(f"expected a JSON object, got {type(value).__name__}")

    if isinstance(value, dict):
        return value
    raise LLMError(f"expected a JSON object, got {type(value).__name__}")


def parse_json_response(raw: str, expect: str) -> Any:
    """Parse a model answer, tolerating fences, prose and wrapper objects.

    A JSON array is also accepted when the model wrapped it in an object
    ({"blocks": [...]}) or when it returned a single element object instead of
    a one-element array.

    When neither the whole answer nor its JSON span parses strictly, the
    answer is handed to json_repair before the attempt is given up.  A repair
    that succeeds is logged as a warning, because it means the model sent
    malformed JSON even if this particular answer could be salvaged.  A
    candidate that parses but has the wrong shape is not repaired: the JSON
    was valid, so the problem is the answer itself.
    """
    cleaned = strip_markdown_fences(raw)
    candidates = [cleaned]
    span = extract_json_span(cleaned)
    if span and span != cleaned:
        candidates.append(span)

    last_error: Exception | None = None
    values: list[Any] = []
    for candidate in candidates:
        try:
            values.append(json.loads(candidate))
        except json.JSONDecodeError as exc:
            last_error = exc
            continue

    if not values:
        repaired = repair_json_response(cleaned)
        if repaired is not None:
            LOG.warning(
                "Recovered malformed JSON with json_repair (strict error: %s)",
                last_error,
            )
            values.append(repaired)

    shape_error: Exception | None = None
    for value in values:
        try:
            return decode_json_candidate(value, expect)
        except LLMError as exc:
            shape_error = exc

    if shape_error is not None and values:
        raise shape_error
    raise LLMError(
        f"could not parse JSON ({last_error}); response starts with "
        f"{raw.strip()[:160]!r}"
    )


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

# Added to every system prompt.  A single backslash before a LaTeX command is
# the single most common way a model produces unparseable JSON ("\alpha" is not
# a legal JSON escape), and the repairer is a fallback, not an excuse.
JSON_ESCAPE_RULES = """
【公式输出规范】
- 如果文本包含极复杂的 LaTeX 公式，请务必输出双反斜杠 \\\\（例如 \\\\alpha、\\\\frac{a}{b}）。
- 如果公式过长难以转义，请用纯文本自然语言描述公式含义，严禁输出单反斜杠。
"""

METADATA_SYSTEM = (
    "You are a precise metadata extraction engine for scientific papers. "
    "You output only valid JSON, with no prose and no Markdown fences."
    + JSON_ESCAPE_RULES
)

METADATA_TEMPLATE = """Extract the metadata of the paper below.

Return a single JSON object with exactly this schema:
{
  "title": string,
  "authors": [string],
  "abstract": string,
  "domain": string,
  "method_tags": [string]
}

Rules:
- title: the paper title, cleaned of LaTeX/Markdown noise.
- authors: full person names only, in reading order. Exclude emails, affiliations, footnote markers and contributions. Use [] if no authors are present.
- abstract: the abstract as plain text, verbatim, with line breaks collapsed to spaces. Do not summarize it.
- domain: exactly ONE of ["NLP", "CV", "Multimodal", "RL", "AI4Science", "ML"]. Choose the most fitting. Machine translation, language modeling, parsing and text generation belong to NLP; image/video tasks to CV; combined text+image tasks to Multimodal; environment/reward/agent learning to RL; biology/chemistry/physics applications to AI4Science; general methods with no clear application area to ML.
- method_tags: all that apply, chosen from ["SSL", "Contrastive Learning", "Transformer", "Diffusion", "DPO", "RLHF", "GAN", "GNN", "Few-shot"]. You may add a short extra tag only if the paper clearly names a method not in this list.
- Do not invent information that is not in the source. If a field is unknown, use "" or [].

TITLE:
{TITLE}

FRONT MATTER:
{FRONT_MATTER}

ABSTRACT SECTION:
{ABSTRACT}
"""

TABLE_SYSTEM = (
    "You are a meticulous table extraction engine for empirical results in "
    "scientific papers. You receive exactly one table plus one or two caption "
    "candidates (the nearest text above and below it). You output only valid "
    "JSON, with no prose and no Markdown fences. Never invent numbers."
    + JSON_ESCAPE_RULES
)

TABLE_TEMPLATE = """The paper is titled: {PAPER_TITLE}

You are given exactly ONE table from this paper. Extract its empirical results.

Return a single JSON object with exactly this schema:
{
  "records": [
    {
      "task": string|null,
      "dataset": string|null,
      "model_name": string,
      "source_row": string,
      "column_key": string|null,
      "metric": string,
      "value": number,
      "is_ours": boolean,
      "hyperparams": object|null,
      "domain_specific": object|null
    }
  ],
  "caption_used": string|null,
  "special_rules_report": {
    "has_blank_cells": boolean,
    "blank_cell_meaning": string|null,
    "blanks_inherit_base": boolean,
    "base_model_name": string|null,
    "columns_traversed": [string],
    "column_blank_rules": [
      {
        "column": string,
        "kind": "evaluation_metric" | "intrinsic_attribute",
        "blank_meaning": "not_tested" | "not_reported" | "inherits_base"
      }
    ],
    "notes": string
  }
}

ISOLATION
- The TABLE is the ONLY source of result values. The caption candidates are context: use them to interpret headers, task names and blank cells, never as a source of extra numbers.
- If a value is not printed in the table, do not emit it.

COLUMN COVERAGE (most important)
- Walk every data column from left to right. A table often has several metric columns (e.g. PPL, BLEU, params, FLOPs). Emit one record for EVERY (row, metric column) pair that has a concrete numeric value.
- Never stop after the first metric and never omit the rightmost metric column.
- Recombine multi-level headers before naming dataset/metric: "BLEU" over "EN-DE"/"EN-FR" -> metric "BLEU", dataset "EN-DE"/"EN-FR"; "WSJ 23 F1" -> dataset "WSJ 23", metric "F1"; "PPL (dev)" -> metric "PPL", dataset "dev".
- When a parameter-count column sits in the results/metric block (e.g. "params x10^6" next to PPL and BLEU), it is a normal metric column: emit a normal record with metric "params*10^6" and the numeric value. Do NOT create a separate `params` field.
- When a parameter count is only a configuration attribute of the row, keep it in `hyperparams` instead.

ROW COVERAGE (mandatory)
- HARD RULE: 严禁跨行合并或去重. Read and emit EVERY data row of the table, in the order printed. Never collapse two rows into one, and never drop a row because it resembles another one.
- Count the rows before you answer. The number of distinct table rows you report must equal the number of data rows printed in the table; dropping a row is an error, never a simplification.
- The same model name legitimately appears several times, each under a different training setting or on a different subset of the evaluation data. Whenever the training setting, the dataset subset or any other distinguishing cell differs, you MUST emit a separate record for each row.
- Two rows are the same record ONLY when every one of their cells is identical. A different Training cell, a different dataset column or a different value always means two records.
- Worked example: in a table whose Training column offers "WSJ only, discriminative" and "semi-supervised", a parser listed under both settings gets TWO records, one per setting -- even though its name is printed twice. Put that setting in `domain_specific` as {"training_setting": "..."} so the two records stay distinguishable.

ROW AND COLUMN IDENTITY (mandatory)
- `source_row` names the printed row this record came from: the row's label from the first column, e.g. "CIFAR10", "AutoAugment | RandAugment", "CNN(16x)". Do not use the whole row of numbers, or the column-header row, as `source_row`.
- `column_key` names the printed column when a row has several result columns or conditions, e.g. a column headed "0.05", "0.07", "EN-DE" or "accuracy". It may be null when the row has one value per metric.
- Emit one record per (printed row, column, metric). Two cells with the same number in different rows or columns are still different cells: give them different `source_row` / `column_key` values, never merge them.
- Do not emit records for header rows, group labels such as "Methods using ViT-B:", blank rows, or rows whose only numbers are configuration values (#Epochs, #Crops, batch size, learning rate).
- `source_row` and `column_key` are structural metadata, not reported numbers. The table is still the only source of values.

CROSS-CELL NUMBERS (mandatory)
- One number is often split across two adjacent cells: the first cell ends with a multiplication sign ("3.3 ·", "2.0 ×", "3.3 *", "3.3 x", "3.3 \\times") and the next cell holds only the exponent, usually as a superscript ("10<sup>18</sup>", "10^18", "10^{18}").
- You MUST recombine such a pair into ONE value before emitting anything: "3.3 ·" + "10<sup>18</sup>" -> 3.3e18.
- Never emit the mantissa and the exponent as two separate records, and never drop the exponent.

CENTRED VALUES SPANNING SEVERAL SUB-COLUMNS (mandatory)
- In the source image a value may be centred across two sub-columns (e.g. "EN-DE" and "EN-FR") instead of being aligned to one of them.
- When such a centred value describes a global property of the whole run -- a training cost, a parameter count, a training time, anything that does not depend on the evaluation set -- you MUST emit one record per sub-column carrying the SAME value: one with dataset "EN-DE", one with dataset "EN-FR".
- This is the ONLY case in which one printed number may appear in several records. It is a duplication across columns, never across rows: copying a value from another row stays forbidden.
- It NEVER applies to a metric measured on a specific test set (BLEU, PPL, F1, accuracy, WER). A single centred BLEU value must not be copied to both datasets: if the table prints no value for a dataset, that dataset gets no record.
- Decide by the metric's nature, not by its position: "Training Cost (FLOPs)" centred over EN-DE/EN-FR -> two records; "BLEU" centred over EN-DE/EN-FR -> no copy.

VALUES
- `value` must be a bare JSON number. Convert scientific notation: 3.3 * 10^18 -> 3.3e18. Remove thousands separators.
- Some HTML tables split a number across adjacent cells (e.g. "3.3 *" and "10^18"); recombine them into one value.
- Skip blank cells; never guess, average, or copy a value from another row. Python may later restore an intrinsic-attribute blank from the base row, but you must not emit it yourself.
- If the table contains only theoretical expressions (O(n^2), formulas, symbols) and no concrete measured number, return "records": [].
- Percentages: keep the numeric part (25.8 for 25.8%) and include "%" in the metric name.

VALUES WITH UNITS AND MARKERS (mandatory)
- `value` is a FLOAT column: it can only hold a bare number. A cell such as "1.2K steps", "8 x A100", "1.5h" or "3.2M params" must still become a number.
- Convert the scale prefix into the number: "1.2K steps" -> 1200, "3.2M params" -> 3200000, "1.5h" -> 1.5.
- Keep the unit and the direction out of `value` and put them in `domain_specific`: {"unit": "steps"}, {"unit": "A100", "count": 8}, {"unit": "hours"}.
- A direction arrow (↑ / ↓) states a direction, not a unit. When the cell is a change or an improvement ("↓ 12%" = a 12% decrease), write it as the decimal 0.12 and record {"direction": "decrease"}. When the arrow only marks a value as better or worse ("88.5 ↑"), keep 88.5 and record {"direction": "increase"} -- do not rescale it.
- If a cell genuinely cannot be reduced to a number (e.g. "Win", "best", "n/a", a formula), DROP that record entirely. Never emit a string in `value` and never invent a number for it.

WIN RATE AND PREFERENCE TABLES (mandatory)
- A table whose header is "Win Rate", "Winrate", "Preference", "Preference Rate" or "% Preferred" reports one metric: name it exactly "Win Rate", whatever wording the header used.
- Convert a verbal cell to the 0-1 scale: "Win" -> 1.0, "Lose" -> 0.0, "Tie" -> 0.5. A numeric cell keeps the number the table printed ("72.3" stays 72.3).
- A tie is 0.5, never 0 and never 1.
- The compared model is part of the record: put the baseline the row was compared against in `domain_specific` as {"baseline": "PPO"} / {"baseline": "DPO"}. It is usually named in the caption or in the column header ("vs. PPO").
- Rows must stay aligned: the model in `model_name` is the one the win rate belongs to, and the baseline is the one it was compared against. Never shift a value onto the neighbouring row while collecting a column, and never swap the two.

DOMAIN-SPECIFIC METRICS (mandatory)
- Domain metrics are extracted as written, never renamed, translated or expanded: RMSD, Docking score, AUC, AUROC, PSNR, SSIM, MAE, MCC, Spearman, Pearson, FID.
- Keep the metric label exactly as the table header prints it, including its unit and any qualifier ("Docking score (kcal/mol)"). Do not normalise it to a "standard" name.
- If a metric is unfamiliar, do not guess what it means and do not substitute a metric you do recognise: emit the header text verbatim as `metric`.
- For biology, medicine, chemistry or physics tasks, add {"domain": "AI4Science"} to `domain_specific` (alongside any unit or baseline already there).

RECORD SHAPE AND HYPERPARAMETERS
- Every record has exactly the fields in the schema above. Never add ad-hoc top-level keys such as `params`, `flops` or `parameters`; a numeric parameter count is an ordinary metric record.
- `hyperparams`: object of the row's explicitly listed configuration settings. Use the column header as a snake_case key (N, d_model, d_ff, h, d_k, d_v, P_drop, epsilon_ls, train_steps). Include ONLY cells that are non-blank for this row. null if none.
- Do not put performance metrics or dataset names in `hyperparams`. A parameter count that is genuinely a configuration attribute of the row belongs here.

NAMES
- `model_name`: the model/configuration exactly as written. For rowspan group labels such as (A), (B), (C), prefix them, e.g. "(A) h=1"; use the base row's label exactly ("base").
- `task`: the task evaluated by this table, inferred from the caption candidates/section (e.g. "Machine Translation", "Constituency Parsing").
- `dataset`: the evaluation dataset as written or implied by the column (e.g. "newstest2014 EN-DE", "WSJ 23", "dev"). null if genuinely absent.
- `metric`: the metric name (e.g. "BLEU", "PPL", "F1", "Training Cost (FLOPs)", "params*10^6").
- `is_ours`: true only for rows belonging to this paper's own model/variants (base/big/(A)... rows of its own architecture); false for cited baselines.

DOMAIN-SPECIFIC
- `domain_specific`: task-specific fields explicitly present, e.g. {"training_setting": "WSJ only, discriminative"} for a Training column. null when none.

BLANK CELLS: TWO KINDS OF COLUMNS
Before reading values, classify EVERY metric column into one of two kinds:
- evaluation_metric: a measured outcome of running the model (BLEU, PPL, F1, accuracy, WER, win-rate). A blank means that variant was not evaluated in that cell: blank_meaning "not_tested" or "not_reported". Such blanks must never be filled.
- intrinsic_attribute: a property determined by the model configuration itself, not by a training/evaluation run (params, FLOPs, training cost, memory footprint, inference latency). A blank here usually means the value is identical to the base model's: blank_meaning "inherits_base" when a caption candidate says so, else "not_reported".
- Emit one `column_blank_rules` entry per metric column, using the column header exactly as printed after joining multi-level headers (e.g. "params*10^6", "Training Cost (FLOPs)", "BLEU").
- A column that is only partly blank is still classified once; the rule describes what its blanks mean.
- If a column has no blanks, you may omit it from `column_blank_rules` or include it with the meaning that would apply; never invent an "inherits_base" rule for an evaluation metric.

SPECIAL RULES REPORT
- `has_blank_cells`: true if any data cell is blank.
- `blank_cell_meaning`: if a caption candidate explicitly explains what a blank means, quote it verbatim; otherwise null.
- `blanks_inherit_base`: true ONLY when the text explicitly says blank/unlisted values equal the base model or default configuration (e.g. "Unlisted values are identical to those of the base model"). false when blanks mean "not reported", "not tested", "N/A", or nothing is said.
- `base_model_name`: exact `model_name` of the base row when blanks_inherit_base is true; otherwise null.
- `columns_traversed`: every data column header, left to right, that you processed.
- `column_blank_rules`: the per-column classification described above. This report decides what Python is allowed to restore later, so be explicit about the kind and the meaning.
- `notes`: one short sentence describing how blanks and multi-level headers were handled.

Return ONLY the JSON object. No prose, no Markdown fences.

SECTION: {SECTION}

CAPTION CANDIDATES (the nearest text above and below the table, in document order):
{CAPTIONS}

CAPTION RULES
- kind=table_caption is a numbered "Table N:" line. kind=figure_caption is a numbered "Figure N:" line; it may describe a multi-panel figure of which this table is one panel. kind=plain_text is unlabelled prose, often an introduction that covers several tables.
- If two candidates are given, exactly one of them describes this table (or neither). Choose by matching the candidate's labels, metrics and model names against the table's own headers and rows. A candidate that contradicts the table is not its caption.
- A caption may define metrics, abbreviations, default settings and what a blank cell means. Use those definitions when naming fields and filling `domain_specific`. Never take a result number from a candidate.
- Report the candidate you used verbatim in `caption_used`; use null when neither describes this table.

TABLE:
{TABLE}
"""

UNIFIED_TEXT_SYSTEM = (
    "You are a precise annotation engine for scientific papers. For every text "
    "block you label its technical content and decide whether it states a "
    "claim. You output only valid JSON, with no prose and no Markdown fences. "
    "Never invent content or claims."
    + JSON_ESCAPE_RULES
)

UNIFIED_TEXT_TEMPLATE = """You are given {COUNT} text blocks from one scientific paper. Handle EACH block on its own: (1) label its technical content, (2) decide whether it states a claim.

Return a JSON array with exactly {COUNT} objects, in the same order as the blocks:
[
  {{
    "block_index": <the number shown in the block header>,
    "content": "<the block's text, verbatim>",
    "chunk_types": ["<label>", ...],
    "claim": null
  }}
]

CHUNK TYPES (job 1)
- VOCABULARY -- the labels already in use. Check this list FIRST and reuse a word from it verbatim whenever one fits: {VOCABULARY}
- MEANINGS: implementation_detail (implementation details / how it works), experiment_setup (experimental settings), experiment_result (results, analysis, discussion of numbers), formula_context (explanation around a formula), related_work (background, prior work), source_code (code or code links), evaluation_metric (discussion of metrics), model_proposal (the proposed model, its motivation and design).
- HARD RULE: 严禁为已有语义创造新词. When a vocabulary word fits, you MUST use it. Never invent a plural, a compound or a near-synonym of a word that is already in the vocabulary: results are only ever experiment_result, never experiment_results / experimental_results / results. A proposed model or its motivation is only ever model_proposal, never model_introduction / model_motivation / proposed_model. A code link is only source_code.
- FREE EXTENSION: only when NO vocabulary word covers the meaning, invent a precise label in English lowercase with underscores (e.g. data_augmentation). A label you invent is added to the vocabulary, so invent one only for a meaning the vocabulary genuinely lacks.
- Give one or more labels per block, ordered most to least important. Never return an empty array.

CLAIMS (job 2)
- claim_type MUST be exactly one of "contribution", "limitation", "assumption", "position", "plan".
  * contribution: what the paper introduces, proposes or achieves.
  * limitation: acknowledged weaknesses, scope restrictions, failure cases.
  * assumption: an explicit premise the method or the evaluation relies on.
  * position: a stance or argument about the field, not a result.
  * plan: planned or future work the authors state they intend to do.
- If the block states no claim, use "claim": null. Most blocks state no claim: prefer precision over recall, and never stretch a plain description into a claim.
- At most ONE claim per block. Keep the single most important one.
- claim.content: the claim as a faithful quote or a concise paraphrase. Keep numbers and qualifiers exactly as stated.
- claim.domain_specific: an object of subfield-specific detail explicitly stated, or null.

OTHER RULES
- Echo `content` exactly as given: do not translate, summarize, shorten or reformat it.
- `block_index` must be the number from the block header, so every block can be matched back.

BLOCKS
{BLOCKS}
"""


def metadata_prompt(title: str, front_matter: str, abstract: str) -> str:
    return (
        METADATA_TEMPLATE.replace("{TITLE}", title or "(unknown)")
        .replace("{FRONT_MATTER}", front_matter or "(none)")
        .replace("{ABSTRACT}", abstract or "(none)")
    )


def render_caption_candidates(captions: tuple[str, ...]) -> str:
    """The candidate list exactly as the table prompt shows it.

    The kind is written next to each candidate so the model can weigh a
    numbered table caption above a figure caption above unlabelled prose.
    """
    if not captions:
        return "(none)"
    return "\n".join(
        f"[C{position}] kind={caption_kind(text)}: {text[:CONTEXT_MAX_CHARS]}"
        for position, text in enumerate(captions, 1)
    )


def table_prompt(unit: TableUnit, paper_title: str, max_chars: int) -> str:
    """Build a prompt containing this table and its caption candidates."""
    return (
        TABLE_TEMPLATE.replace("{PAPER_TITLE}", paper_title or "(unknown)")
        .replace("{SECTION}", unit.sec_title or "(unknown)")
        .replace("{CAPTIONS}", render_caption_candidates(unit.captions))
        .replace("{TABLE}", truncate(unit.table, max_chars))
    )


def render_block(block_id: int, block: TextBlock, max_chars: int) -> str:
    """One labelled block inside the unified prompt.

    The header deliberately shows only the batch-local id: the section-scoped
    `block_index` would collide with it, and the model only has to echo a
    single number back.
    """
    return (
        f"[Block {block_id}] Section: {block.sec_title or '(unknown)'}\n"
        f"{truncate(block.content, max_chars)}"
    )


def unified_text_prompt(
    batch: Sequence[TextBlock],
    paper_title: str,
    max_chars: int,
    vocab: ChunkVocabulary,
) -> str:
    """Build one batch prompt carrying the chunk vocabulary as it stands."""
    blocks = "\n\n".join(
        render_block(position, block, max_chars)
        for position, block in enumerate(batch, start=1)
    )
    return (
        UNIFIED_TEXT_TEMPLATE.replace("{COUNT}", str(len(batch)))
        .replace("{VOCABULARY}", vocab.render())
        .replace("{BLOCKS}", blocks)
        + f"\n\nPAPER TITLE: {paper_title or '(unknown)'}\n"
    )


# --------------------------------------------------------------------------- #
# Validation and normalisation
# --------------------------------------------------------------------------- #


def as_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value or None
    return None


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalised = value.strip().lower()
        if normalised in {"true", "yes", "y", "1", "ours", "proposed"}:
            return True
        if normalised in {"false", "no", "n", "0", "baseline"}:
            return False
    return None


def as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        match = re.search(r"-?\d+", value)
        if match:
            return int(match.group(0))
    return None


def sanitise_json(value: Any) -> Any:
    """Make model output safe for json.dump(allow_nan=False)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): sanitise_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitise_json(item) for item in value]
    return value


SCI_NOTATION_RE = re.compile(
    r"^([+-]?\d+(?:\.\d+)?)\s*(?:[xX*])?\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?$"
)
E_NOTATION_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*[eE]\s*([+-]?\d+)$")
SUP_RE = re.compile(r"<sup>\s*([+-]?\d+)\s*</sup>", re.IGNORECASE)


def parse_numeric(value: Any) -> float:#数值归一化
    """Coerce a model-supplied value to float, including scientific notation.

    Accepts numbers already parsed by JSON, "3.3e18", and strings such as
    "3.3 * 10^18", "3.3 x 10^{18}" or "3.3 · 10<sup>18</sup>".
    """
    if value is None or isinstance(value, bool):
        raise ValueError("missing or boolean value")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        text = (
            text.replace("−", "-")
            .replace("–", "-")
            .replace("×", "x")
            .replace("·", "*")
            .replace("⋅", "*")
        )
        text = SUP_RE.sub(r"^\1", text)
        text = text.replace(",", "").replace("%", "").strip()
        # Best-result markers used by many tables, e.g. "28.4*" or "28.4**".
        text = text.strip("*†‡ ")
        text = re.sub(r"\s+", " ", text)
        match = SCI_NOTATION_RE.match(text) or E_NOTATION_RE.match(text)
        if match:
            number = float(match.group(1)) * (10.0 ** int(match.group(2)))
        else:
            number = float(text)
    if not math.isfinite(number):
        raise ValueError("non-finite value")
    return number


PARAM_SUFFIX = {"k": 1e-3, "m": 1.0, "b": 1e3, "t": 1e6}


def parse_params(value: Any) -> float | None:
    """Parse a model-size cell into millions of parameters."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"n/a", "na", "-", "null", "none"}:
        return None
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([kKmMbBtT])?", text)
    if not match:
        return None
    number = float(match.group(1))
    suffix = (match.group(2) or "m").lower()
    number *= PARAM_SUFFIX.get(suffix, 1.0)
    return number if math.isfinite(number) else None


def normalise_domain(value: Any) -> str | None:
    text = as_str(value)
    if not text:
        return None
    key = " ".join(text.lower().split())
    for domain in DOMAINS:
        if key == domain.lower():
            return domain
    if key in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[key]
    for domain in DOMAINS:
        if domain.lower() in key:
            return domain
    for alias, domain in DOMAIN_ALIASES.items():
        if alias in key:
            return domain
    return None


def normalise_method_tags(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    tags: list[str] = []
    for item in value:
        tag = as_str(item)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


EXPERIMENT_STANDARD_FIELDS = {
    "exp_group_id",
    "evidence_path",
    "task",
    "dataset",
    "model_name",
    "metric",
    "value",
    "is_ours",
    "hyperparams",
    "domain_specific",
}
# A top-level key (same level as "metric"/"value") that names a parameter
# count.  Only top-level keys are considered: the same key inside
# `hyperparams` is configuration and must stay there.
PARAM_KEY_RE = re.compile(r"^\s*(?:#\s*)?(?:params?|parameters?)\b.*$", re.IGNORECASE)

# A win-rate table names its metric any of these ways; the record is filed
# under the one canonical label so RLHF/DPO results are comparable across
# papers.
WIN_RATE_METRIC_RE = re.compile(
    r"^\s*(?:win\s*[-_ ]?\s*rate|winrate|preference(?:\s*rate)?|"
    r"pct\.?\s*preferred|preferred)\s*(?:\(\s*%?\s*\)|%)?\s*$",
    re.IGNORECASE,
)
WIN_RATE_METRIC_LABEL = "Win Rate"
# Verdicts a win-rate table may print instead of a number.  An exact token only:
# "wins" or "winner" must not be read as "win".
WIN_VERDICT_VALUES = {
    "win": 1.0,
    "winner": 1.0,
    "lose": 0.0,
    "loss": 0.0,
    "loses": 0.0,
    "tie": 0.5,
    "draw": 0.5,
    "tied": 0.5,
}

# A cell the model echoed verbatim instead of reducing to the number the FLOAT
# column needs: "1.2K steps", "8 x A100", "1.5h", "128GB", "12%", "↓ 12%",
# "88.5 ↑".  The number is recovered and the unit/direction are handed back
# separately for `domain_specific`.
MEASURED_VALUE_RE = re.compile(
    r"^(?P<lead>[↑↓+±]{0,2})?\s*"
    r"(?P<number>[+-]?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?)\s*"
    r"(?P<scale>[kKmMbBtT](?![A-Za-z]))?\s*"
    r"(?:[x×*]\s*)?"
    r"(?P<unit>[A-Za-z%µ°][A-Za-z0-9%µ°·/^\-]*)?\s*"
    r"(?P<trail>[↑↓]+)?$"
)
MEASURED_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}
DIRECTION_MARKERS = {"↑": "increase", "↓": "decrease", "±": "difference", "+": "increase"}


def win_rate_metric(metric: Any) -> bool:
    return bool(WIN_RATE_METRIC_RE.match(as_str(metric) or ""))


def canonical_metric(metric: str) -> str:
    """File every win-rate/preference column under one label."""
    return WIN_RATE_METRIC_LABEL if win_rate_metric(metric) else metric


def parse_measured_value(value: Any, metric: str) -> tuple[float, dict[str, Any]] | None:
    """Recover a number from a cell the model copied out verbatim.

    This is the Python-side half of the units rule: the prompt asks the model
    to reduce "1.2K steps" to 1200 with {"unit": "steps"}, and this rescues the
    row when it answers with the cell instead.  Returns the number and the
    extra `domain_specific` fields it implies, or None when nothing numeric can
    be recovered -- "n/a", "best" and formulas are dropped, never guessed.

    A leading direction marker before a percentage is read as a stated change,
    the same way the prompt describes it: "↓ 12%" is 0.12 with
    {"direction": "decrease"}, not 12.  A trailing marker after a percentage is
    a verdict about a measured value and never rescales it ("88.5% ↑" stays
    88.5).  No other cell is rescaled on the strength of a marker.
    """
    if value is None or isinstance(value, bool):
        return None

    text = as_str(value)
    if not text:
        return None

    verdict = text.lower().strip(" .")
    if win_rate_metric(metric) and verdict in WIN_VERDICT_VALUES:
        # The marker keeps a converted verdict apart from a percentage: a bare
        # 1.0 from "Win" and a bare 1.0 from "1.0%" would otherwise look alike.
        return WIN_VERDICT_VALUES[verdict], {"converted_from": "win_lose_tie"}

    match = MEASURED_VALUE_RE.match(
        text.replace("−", "-").replace("–", "-").replace("×", "x").replace("·", "x")
    )
    if not match:
        return None

    number = float(match.group("number").replace(",", ""))
    scale = match.group("scale")
    if scale:
        number *= MEASURED_SCALE[scale.lower()]

    extra: dict[str, Any] = {}
    unit = (match.group("unit") or "").strip()
    if unit:
        extra["unit"] = unit
    lead = (match.group("lead") or "").strip()
    trail = (match.group("trail") or "").strip()
    marker = lead or trail
    if marker and marker[0] in DIRECTION_MARKERS:
        extra["direction"] = DIRECTION_MARKERS[marker[0]]
    if lead and unit == "%":
        number /= 100.0

    if not math.isfinite(number):
        return None
    return number, extra


def parse_metric_value(value: Any, metric: str) -> tuple[float, dict[str, Any]]:
    """Parse a metric value into (number, extra domain_specific fields).

    Four routes, in order: a plain number or scientific notation; a
    parameter-count cell such as "65M" for a parameter-count metric; a printed
    cell such as "1.2K steps"/"8 x A100"/"1.5h"; and a verdict in a win-rate
    table ("Win"/"Lose"/"Tie").  The second element is what the caller must
    merge into `domain_specific` -- the FLOAT column can hold the number only.

    Raises ValueError when nothing numeric can be recovered; the caller drops
    the record rather than storing a placeholder.
    """
    try:
        return parse_numeric(value), {}
    except (TypeError, ValueError):
        pass

    if PARAM_KEY_RE.match(metric):
        params = parse_params(value)
        if params is not None:
            return params, {}

    measured = parse_measured_value(value, metric)
    if measured is not None:
        return measured

    raise ValueError(f"cannot read a number from {value!r}")


def merge_domain_specific(
    base: dict[str, Any] | None, extra: dict[str, Any]
) -> dict[str, Any] | None:
    """Add Python-recovered unit/direction fields without overriding the model.

    The model's own `domain_specific` wins on conflict: it saw the caption and
    the whole table, and it is the one that is supposed to have put the unit
    there in the first place.
    """
    merged = dict(base or {})
    for key, value in extra.items():
        merged.setdefault(key, value)
    return merged or None


def metric_label_from_key(key: str) -> str:
    """Turn a metric-position key into a metric label: 'params ×10^6' -> 'params*10^6'."""
    text = key.strip()
    text = re.sub(
        r"\b(params?|parameters?)\s*[×x]\s*(10\s*\^?\s*6)",
        r"\1*\2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*\*\s*", "*", text)
    return re.sub(r"\s+", " ", text).strip()


def build_experiment_shell(
    row: dict[str, Any], unit: TableUnit, group_id: str
) -> dict[str, Any] | None:
    model_name = as_str(row.get("model_name"))
    if not model_name:
        LOG.warning("Ignoring row without model_name (%s): %r", unit.evidence_path, row)
        return None

    is_ours = as_bool(row.get("is_ours"))
    if is_ours is None:
        LOG.warning(
            "Missing/invalid is_ours for %r (%s); defaulting to false",
            model_name,
            unit.evidence_path,
        )
        is_ours = False

    domain_specific = sanitise_json(as_dict(row.get("domain_specific")))
    source_row = as_str(row.get("source_row"))
    if source_row:
        domain_specific = dict(domain_specific or {})
        domain_specific.setdefault("row_key", source_row)
    column_key = as_str(row.get("column_key"))
    if column_key:
        domain_specific = dict(domain_specific or {})
        domain_specific.setdefault("column_key", column_key)

    return {
        "exp_group_id": group_id,
        "task": as_str(row.get("task")),
        "dataset": as_str(row.get("dataset")),
        "model_name": model_name,
        "metric": None,
        "value": None,
        "hyperparams": sanitise_json(as_dict(row.get("hyperparams"))),
        "is_ours": is_ours,
        "domain_specific": domain_specific,
        # The block we sent is authoritative, not the model's copy of the path.
        "evidence_path": unit.evidence_path,
    }


def normalise_experiment_row(
    row: Any, unit: TableUnit, group_id: str
) -> dict[str, Any] | None:
    """Build the standard record when the model put a value in metric/value."""
    if not isinstance(row, dict):
        LOG.warning(
            "Ignoring non-object row from %s: %r",
            unit.evidence_path,
            str(row)[:120],
        )
        return None

    shell = build_experiment_shell(row, unit, group_id)
    if shell is None:
        return None

    metric = as_str(row.get("metric"))
    if not metric:
        LOG.warning(
            "Ignoring row without metric (%s, model=%r): %r",
            unit.evidence_path,
            row.get("model_name"),
            str(row)[:160],
        )
        return None

    raw_value = row.get("value")
    try:
        value, recovered = parse_metric_value(raw_value, metric)
    except (TypeError, ValueError):
        LOG.warning(
            "Ignoring non-numeric value %r (%s, model=%r, metric=%r)",
            raw_value,
            unit.evidence_path,
            row.get("model_name"),
            metric,
        )
        return None

    if recovered:
        LOG.info(
            "    recovered %r -> %s from the cell text (%s)",
            raw_value,
            value,
            unit.evidence_path,
        )

    shell["metric"] = canonical_metric(metric)
    shell["value"] = value
    shell["domain_specific"] = merge_domain_specific(shell["domain_specific"], recovered)
    return shell


def embedded_metric_records(
    row: Any, unit: TableUnit, group_id: str
) -> list[dict[str, Any]]:
    """Convert ad-hoc top-level metric keys into standard records.

    If the model answers with {"model_name": ..., "params*10^6": 65} instead
    of {"metric": "params*10^6", "value": 65}, the key is in the metric
    position and becomes a normal record.  Keys inside `hyperparams` are
    deliberately never inspected: a parameter count that is configuration
    must stay in `hyperparams`.
    """
    if not isinstance(row, dict):
        return []

    shell = build_experiment_shell(row, unit, group_id)
    if shell is None:
        return []

    main_metric = as_str(row.get("metric"))
    main_key = " ".join(main_metric.lower().split()) if main_metric else None
    records: list[dict[str, Any]] = []

    for key, raw_value in row.items():
        if key in EXPERIMENT_STANDARD_FIELDS or not PARAM_KEY_RE.match(str(key)):
            continue
        metric = metric_label_from_key(str(key))
        if main_key and " ".join(metric.lower().split()) == main_key:
            continue
        try:
            value, recovered = parse_metric_value(raw_value, metric)
        except (TypeError, ValueError):
            LOG.warning(
                "Ignoring non-numeric top-level key %r=%r (%s)",
                key,
                raw_value,
                unit.evidence_path,
            )
            continue
        record = dict(shell)
        record["metric"] = canonical_metric(metric)
        record["value"] = value
        record["domain_specific"] = merge_domain_specific(
            shell["domain_specific"], recovered
        )
        records.append(record)

    return records


def _blank_kind(value: Any) -> str:
    text = (as_str(value) or "").lower()
    if re.search(r"intrinsic|attribute|architectur|param|flop|footprint|latenc", text):
        return "intrinsic"
    if re.search(r"eval|result|metric|performance|score|accuracy|quality", text):
        return "evaluation"
    return "unknown"


def _blank_meaning(value: Any) -> str:
    text = (as_str(value) or "").lower().replace("_", " ")
    if INHERIT_BLANK_RE.search(text):
        return "inherits_base"
    if NOT_MEANINGFUL_BLANK_RE.search(text):
        return "not_reported"
    if re.search(r"blank|empty|missing|未填|空白", text):
        return "not_reported"
    return "unknown"


def normalise_column_blank_rules(raw: Any) -> list[dict[str, str]]:
    """Normalise the per-column blank classification.

    Accepts the documented array of objects, or a mapping
    {"<column>": "<meaning>"} for models that answer more compactly.
    """
    if isinstance(raw, dict):
        items: list[Any] = []
        for column, value in raw.items():
            if isinstance(value, dict):
                items.append({"column": column, **value})
            else:
                items.append({"column": column, "blank_meaning": value})
    elif isinstance(raw, list):
        items = raw
    else:
        return []

    rules: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        column = as_str(
            item.get("column")
            or item.get("metric")
            or item.get("header")
            or item.get("name")
        )
        if not column:
            continue
        rules.append(
            {
                "column": column,
                "kind": _blank_kind(item.get("kind") or item.get("type")),
                "blank_meaning": _blank_meaning(
                    item.get("blank_meaning") or item.get("meaning")
                ),
            }
        )
    return rules


def normalise_special_rules(raw: Any) -> dict[str, Any]:
    """Validate the model's self-report about blank cells."""
    report = raw if isinstance(raw, dict) else {}

    columns = report.get("columns_traversed")
    if isinstance(columns, list):
        traversed = [text for item in columns if (text := as_str(item))]
    else:
        traversed = []
        text = as_str(columns)
        if text:
            traversed = [part.strip() for part in text.split(",") if part.strip()]

    column_rules = report.get("column_blank_rules")
    if column_rules is None:
        column_rules = report.get("column_blank_semantics")

    return {
        "has_blank_cells": as_bool(report.get("has_blank_cells")),
        "blank_cell_meaning": as_str(report.get("blank_cell_meaning")),
        "blanks_inherit_base": as_bool(report.get("blanks_inherit_base")),
        "base_model_name": as_str(report.get("base_model_name")),
        "columns_traversed": traversed,
        "column_blank_rules": normalise_column_blank_rules(column_rules),
        "notes": as_str(report.get("notes")) or "",
    }


def should_fill(report: dict[str, Any]) -> bool:
    """Decide whether blank cells mean 'inherits the base configuration'.

    An explicit boolean from the model wins.  Only when it is absent do we fall
    back to keyword matching on the quoted caption/notes.  "Not reported" and
    "not tested" never trigger a fill.
    """
    flag = report.get("blanks_inherit_base")
    if flag is True:
        return True
    if flag is False:
        return False

    text = " ".join(
        part
        for part in (report.get("blank_cell_meaning"), report.get("notes"))
        if isinstance(part, str) and part
    )
    if not text:
        return False
    if NOT_MEANINGFUL_BLANK_RE.search(text) and not INHERIT_BLANK_RE.search(text):
        return False
    return bool(INHERIT_BLANK_RE.search(text))


def _norm_model_name(name: Any) -> str:
    text = " ".join(str(name or "").lower().split())
    text = re.sub(r"\[[^\]]*\]", "", text)  # citation markers
    text = text.replace("model", " ")  # "base model" == "base"
    return re.sub(r"[^a-z0-9]+", "", text)


def find_base_record(
    exp_group: list[dict[str, Any]], base_model_name: str
) -> dict[str, Any] | None:
    target = _norm_model_name(base_model_name)
    if not target:
        return None

    exact = [row for row in exp_group if _norm_model_name(row.get("model_name")) == target]
    if exact:
        return exact[0]

    partial = [
        row
        for row in exp_group
        if target in _norm_model_name(row.get("model_name"))
        or _norm_model_name(row.get("model_name")) in target
    ]
    if not partial:
        return None
    # The base row normally carries the most hyperparameters; among ties pick
    # the shortest label (the bare "base" rather than "base (A, h=1)").
    return min(
        partial,
        key=lambda row: (
            -len(row.get("hyperparams") or {}),
            len(str(row.get("model_name") or "")),
        ),
    )


def fill_missing_values(
    exp_group: list[dict[str, Any]], base_model_name: str
) -> dict[str, Any]:
    """Copy the base row's hyperparams into incomplete group members.

    Only called when the special-rules report explicitly states that blank
    cells inherit the base configuration.  Mutates ``exp_group`` in place and
    returns a small audit record.  Metric records (including parameter-count
    metrics) and model names are never copied.
    """
    audit: dict[str, Any] = {
        "triggered": True,
        "base_model_name": base_model_name,
        "base_found": False,
        "records_filled": 0,
        "fields_filled": 0,
        "reason": None,
    }
    if not base_model_name:
        audit["reason"] = "no base_model_name in report"
        return audit

    base = find_base_record(exp_group, base_model_name)
    if base is None:
        audit["reason"] = "base record not found in group"
        LOG.warning(
            "Blank cells inherit the base, but %r is not among the extracted rows",
            base_model_name,
        )
        return audit

    audit["base_found"] = True
    base_hyperparams = dict(base.get("hyperparams") or {})

    for row in exp_group:
        if row is base:
            continue

        changed = 0
        hyperparams = dict(row.get("hyperparams") or {})
        for key, value in base_hyperparams.items():
            if key not in hyperparams or hyperparams[key] in (None, ""):
                hyperparams[key] = value
                changed += 1
        if hyperparams:
            row["hyperparams"] = hyperparams

        if changed:
            audit["records_filled"] += 1
            audit["fields_filled"] += changed

    LOG.info(
        "    fill_missing_values: base=%r, %d rows completed (%d fields)",
        base_model_name,
        audit["records_filled"],
        audit["fields_filled"],
    )
    return audit


def _norm_metric_name(name: Any) -> str:
    """Compare metric labels: 'params ×10^6' == 'params*10^6' == 'Params (x10^6)'."""
    text = "" if name is None else str(name).lower()
    # "params \times 10^6" (MinerU LaTeX) == "params ×10^6" == "params*10^6".
    text = re.sub(r"\\(?:times|cdot|ast)\b", "x", text)
    text = text.replace("×", "x").replace("·", "x").replace("−", "-")
    text = re.sub(
        r"[*x]\s*10\s*(?:\^|\*\*)?\s*\{?\s*(\d+)\s*\}?", r"e\1", text
    )
    return re.sub(r"[^a-z0-9]+", "", text)


def metric_matches_column(metric: Any, column: Any) -> bool:
    left, right = _norm_metric_name(metric), _norm_metric_name(column)
    if not left or not right:
        return False
    if left == right:
        return True
    # "FLOPs" should match "Training Cost (FLOPs)".
    return len(left) >= 3 and len(right) >= 3 and (left in right or right in left)


def inheritable_metric_columns(report: dict[str, Any]) -> list[str]:
    """Columns whose blank cells the report says are inherited from the base row.

    Only intrinsic attributes (params, FLOPs, cost) qualify.  Evaluation
    metrics (BLEU, PPL, F1) are never restored: their blanks mean the variant
    was not evaluated and must stay missing.
    """
    global_inherit = report.get("blanks_inherit_base") is True
    columns: list[str] = []
    for rule in report.get("column_blank_rules") or []:
        if rule.get("kind") != "intrinsic":
            continue
        meaning = rule.get("blank_meaning")
        if meaning == "inherits_base" or (meaning == "unknown" and global_inherit):
            if rule["column"] not in columns:
                columns.append(rule["column"])
    return columns


def _same_context(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """True when dataset/task agree, treating an absent value as compatible."""
    def norm(value: Any) -> str:
        return " ".join(str(value).lower().split()) if value else ""

    for field in ("dataset", "task"):
        a, b = norm(left.get(field)), norm(right.get(field))
        if a and b and a != b:
            return False
    return True


def fill_inherited_metrics(
    exp_group: list[dict[str, Any]], report: dict[str, Any]
) -> dict[str, Any]:
    """Copy an intrinsic-attribute metric (params, FLOPs) from base to variants.

    The model reports which columns are intrinsic attributes whose blanks mean
    "identical to the base model".  For each such column, every variant row
    that has no value gets a record copied from the base row -- with the
    variant's own `model_name` and `hyperparams`.  Evaluation-metric columns
    are excluded before this function is called, so a missing BLEU/PPL is
    never invented.
    """
    audit: dict[str, Any] = {
        "triggered": False,
        "base_model_name": as_str(report.get("base_model_name")),
        "base_found": False,
        "columns": [],
        "metrics": [],
        "records_filled": 0,
        "skipped_non_ours": 0,
        "reason": None,
    }

    columns = inheritable_metric_columns(report)
    if not columns:
        audit["reason"] = "no intrinsic column reported as inheriting the base"
        return audit
    audit["triggered"] = True
    audit["columns"] = columns

    base_model_name = as_str(report.get("base_model_name"))
    if not base_model_name:
        audit["reason"] = "no base_model_name in report"
        return audit

    anchor = find_base_record(exp_group, base_model_name)
    if anchor is None:
        audit["reason"] = "base record not found in group"
        LOG.warning(
            "Blank intrinsic attributes inherit the base, but %r is not among "
            "the extracted rows",
            base_model_name,
        )
        return audit

    base_key = _norm_model_name(anchor.get("model_name"))
    base_rows = [
        row for row in exp_group if _norm_model_name(row.get("model_name")) == base_key
    ]
    templates = [
        row
        for row in base_rows
        if any(metric_matches_column(row.get("metric"), column) for column in columns)
    ]
    if not templates:
        audit["reason"] = "the base row has no record for the inheritable columns"
        return audit
    audit["base_found"] = True

    variants: dict[str, list[dict[str, Any]]] = {}
    for row in exp_group:
        key = _norm_model_name(row.get("model_name"))
        if not key or key == base_key:
            continue
        variants.setdefault(key, []).append(row)

    def already_present(rows: list[dict[str, Any]], template: dict[str, Any]) -> bool:
        target = _norm_metric_name(template.get("metric"))
        return any(
            _norm_metric_name(row.get("metric")) == target
            and _same_context(row, template)
            for row in rows
        )

    additions: list[dict[str, Any]] = []
    for rows in variants.values():
        if not any(row.get("is_ours") for row in rows):
            audit["skipped_non_ours"] += 1
            continue

        variant_name = as_str(rows[0].get("model_name"))
        variant_hp = next(
            (row.get("hyperparams") for row in rows if row.get("hyperparams")), None
        )
        for template in templates:
            if already_present(rows, template):
                continue
            record = dict(template)
            record["model_name"] = variant_name
            record["is_ours"] = True
            if variant_hp:
                record["hyperparams"] = dict(variant_hp)
            additions.append(record)
            rows.append(record)  # keep later templates from duplicating it
            audit["records_filled"] += 1
            metric = as_str(template.get("metric"))
            if metric and metric not in audit["metrics"]:
                audit["metrics"].append(metric)

    if additions:
        exp_group.extend(additions)

    LOG.info(
        "    fill_inherited_metrics: base=%r, %d records restored for %s",
        base_model_name,
        audit["records_filled"],
        ", ".join(audit["metrics"]) or "(none)",
    )
    return audit


def synchronise_row_metadata(exp_group: list[dict[str, Any]]) -> int:
    """Share metadata across records of the same configuration.

    One table row often becomes several records (one per metric column).  The
    model may list `h`, `d_k`, ... on only one of them.  Before filling blanks
    from the base row we propagate values between siblings, but only for keys
    whose explicit values do not conflict -- a generic model name such as "(A)"
    must never merge the h=1 and h=16 configurations.
    """
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in exp_group:
        by_model.setdefault(_norm_model_name(row.get("model_name")), []).append(row)

    changed_rows = 0
    for rows in by_model.values():
        if len(rows) < 2:
            continue

        values: dict[str, dict[str, Any]] = {}
        for row in rows:
            for name, value in (row.get("hyperparams") or {}).items():
                if value not in (None, ""):
                    values.setdefault(name, {})[json.dumps(value, sort_keys=True)] = value

        agreed = {
            name: next(iter(options.values()))
            for name, options in values.items()
            if len(options) == 1
        }

        for row in rows:
            changed = False
            hyperparams = dict(row.get("hyperparams") or {})
            for name, value in agreed.items():
                if name not in hyperparams or hyperparams[name] in (None, ""):
                    hyperparams[name] = value
                    changed = True
            if hyperparams:
                row["hyperparams"] = hyperparams
            if changed:
                changed_rows += 1

    return changed_rows


def experiment_key(row: dict[str, Any]) -> tuple[Any, ...]:
    def norm(value: Any) -> Any:
        return " ".join(str(value).lower().split()) if value is not None else ""

    domain = row.get("domain_specific")
    row_key = domain.get("row_key") if isinstance(domain, dict) else None
    return tuple(
        norm(row.get(field))
        for field in (
            "task",
            "dataset",
            "model_name",
            "metric",
            "value",
            "is_ours",
            json.dumps(row.get("hyperparams"), sort_keys=True, ensure_ascii=False),
            json.dumps(row.get("domain_specific"), sort_keys=True, ensure_ascii=False),
            row_key,
        )
    )


# --------------------------------------------------------------------------- #
# Label and claim normalisation (text stage)
# --------------------------------------------------------------------------- #

WORD_SEP_RE = re.compile(r"[\s_]+")
NON_WORD_RE = re.compile(r"[^\w]+")


def slugify(text: str) -> str:
    """Lowercase a label and join its words with underscores.

    ``\\w`` is Unicode-aware, so a CJK label survives instead of collapsing to
    an empty string the way an ASCII-only filter would.
    """
    cleaned = NON_WORD_RE.sub("_", text.strip().lower())
    return WORD_SEP_RE.sub("_", cleaned).strip("_")


def singularise(tag: str) -> str:
    if tag.endswith("ies") and len(tag) > 4:
        return tag[:-3] + "y"
    if tag.endswith("s") and not tag.endswith("ss") and len(tag) > 3:
        return tag[:-1]
    return tag


# A label the model coins itself must be an English lowercase word joined by
# underscores, so the vocabulary cannot fill up with prose, CJK or code.
NEW_CHUNK_TYPE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
MAX_CHUNK_TYPE_CHARS = 48


def is_usable_chunk_type(tag: str) -> bool:
    return (
        bool(tag)
        and len(tag) <= MAX_CHUNK_TYPE_CHARS
        and NEW_CHUNK_TYPE_RE.match(tag) is not None
    )


class ChunkVocabulary:
    """The chunk_types label library, persisted as JSON.

    The file holds the canonical labels and the synonym table that folds
    near-misses onto them::

        {"chunk_types": ["implementation_detail", ...],
         "aliases": {"code_link": "source_code", ...}}

    A bare JSON array is accepted as well, for a hand-written file.  The
    vocabulary grows as the pipeline runs: a label the model coins that no
    vocabulary word covers is appended to `chunk_types` and saved, so the next
    prompt already offers it and the model stops coining synonyms for it.
    """

    def __init__(
        self,
        path: Path,
        types: Iterable[str] = (),
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.path = path
        self.types: list[str] = list(types)
        self.aliases: dict[str, str] = dict(aliases or {})
        # New labels this run appended to the file, and how many model labels
        # were folded onto an existing word instead of becoming new ones.
        self.added: list[str] = []
        self.mapped: int = 0
        self._dirty = False
        self._reindex()

    @classmethod
    def load(cls, path: Path, create: bool = True) -> ChunkVocabulary:
        """Read the vocabulary file, creating it from the seeds when absent.

        A missing or unreadable file is not fatal: the built-in standard labels
        keep the pipeline running, and a file that cannot be written only costs
        the learning, not the run.
        """
        if not path.is_file():
            vocab = cls(path, SEED_CHUNK_TYPES, SEED_CHUNK_TYPE_ALIASES)
            if create:
                try:
                    vocab.save()
                except OSError as exc:
                    LOG.warning("Cannot create %s: %s", path, exc)
                else:
                    LOG.info(
                        "Created %s with the %d standard label(s)",
                        path,
                        len(vocab.types),
                    )
            return vocab

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            LOG.warning(
                "Cannot read %s (%s); using the built-in standard vocabulary",
                path,
                exc,
            )
            return cls(path, SEED_CHUNK_TYPES, SEED_CHUNK_TYPE_ALIASES)

        if isinstance(data, list):
            raw_types, raw_aliases = data, {}
        elif isinstance(data, dict):
            raw_types = data.get("chunk_types")
            raw_aliases = data.get("aliases")
        else:
            LOG.warning(
                "Ignoring %s: expected a JSON array or object, got %s",
                path,
                type(data).__name__,
            )
            return cls(path, SEED_CHUNK_TYPES, SEED_CHUNK_TYPE_ALIASES)

        types: list[str] = []
        for item in raw_types if isinstance(raw_types, list) else []:
            tag = slugify(str(item))
            if tag and tag not in types:
                types.append(tag)
        if not types:
            LOG.warning(
                "%s lists no usable label; falling back to the standard vocabulary",
                path,
            )
            types = list(SEED_CHUNK_TYPES)

        # The file's own table wins; the seeds fill in what it does not cover.
        aliases = dict(SEED_CHUNK_TYPE_ALIASES)
        if isinstance(raw_aliases, dict):
            for alias, canonical in raw_aliases.items():
                alias_tag = slugify(str(alias))
                canonical_tag = slugify(str(canonical))
                if alias_tag and canonical_tag:
                    aliases[alias_tag] = canonical_tag

        return cls(path, types, aliases)

    def _reindex(self) -> None:
        """Index the labels by their sorted tokens, so word order cannot fork."""
        self._by_tokens: dict[str, str] = {}
        for label in self.types:
            self._by_tokens.setdefault(self._token_key(label), label)

    @staticmethod
    def _token_key(tag: str) -> str:
        return "_".join(sorted(tag.split("_")))

    @property
    def dirty(self) -> bool:
        return self._dirty

    def lookup(self, tag: str) -> str | None:
        """Resolve a slugified label to a vocabulary word, or None if it is new."""
        if not tag:
            return None
        if tag in self.types:
            return tag
        if tag in self.aliases:
            return self.aliases[tag]
        # Generic fallback: "experiment_results" -> "experiment_result".
        singular = singularise(tag)
        if singular != tag:
            if singular in self.types:
                return singular
            if singular in self.aliases:
                return self.aliases[singular]
        # "setup_experiment" is the same label as "experiment_setup".
        return self._by_tokens.get(self._token_key(tag))

    def add(self, tag: str) -> bool:
        """Append a genuinely new label, marking the file for saving."""
        if tag in self.types or not is_usable_chunk_type(tag):
            return False
        self.types.append(tag)
        self._by_tokens.setdefault(self._token_key(tag), tag)
        self.added.append(tag)
        self._dirty = True
        return True

    def save(self) -> None:
        """Write the vocabulary out, replacing the file atomically."""
        payload = {
            "chunk_types": self.types,
            "aliases": dict(sorted(self.aliases.items())),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)
        self._dirty = False

    def render(self) -> str:
        """The vocabulary as one prompt-ready line."""
        return ", ".join(self.types)


def load_chunk_vocabulary(path: Path, create: bool = True) -> ChunkVocabulary:
    vocab = ChunkVocabulary.load(path, create=create)
    LOG.info(
        "Chunk vocabulary: %d label(s) from %s", len(vocab.types), vocab.path
    )
    return vocab


def normalise_chunk_types(raw: Any, vocab: ChunkVocabulary) -> list[str]:
    """Force model output into clean, deduplicated chunk labels.

    Accepts an array, a single string ("a, b"), or an object wrapping either.
    A label the vocabulary knows -- directly, as a synonym, as a plural or as
    the same words in another order -- becomes the vocabulary word.  A label
    the vocabulary does not know is a genuine addition and is appended to it,
    unless it is not English lowercase with underscores, in which case it is
    dropped.  Returns [] when nothing usable is present: an unlabelled block is
    dropped rather than stored under a placeholder label.
    """
    if isinstance(raw, dict):
        for key in CHUNK_TYPE_KEY_ALIASES:
            if key in raw:
                raw = raw[key]
                break
        else:
            lists = [value for value in raw.values() if isinstance(value, list)]
            raw = lists[0] if lists else []
    if isinstance(raw, str):
        raw = [part for part in re.split(r"[,\n;/|]+", raw) if part.strip()]
    if not isinstance(raw, (list, tuple, set)):
        return []

    tags: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        tag = slugify(item)
        canonical = vocab.lookup(tag)
        if canonical is None:
            if not is_usable_chunk_type(tag):
                LOG.warning(
                    "Dropping label %r: a chunk label must be English lowercase "
                    "words joined by underscores",
                    item[:60],
                )
                continue
            canonical = tag
            if vocab.add(tag):
                LOG.info("New chunk type %r added to %s", tag, vocab.path)
        elif canonical != tag:
            vocab.mapped += 1
            LOG.debug("Label %r folded onto the existing %r", tag, canonical)
        if canonical not in tags:
            tags.append(canonical)
    return tags


def normalise_claim_type(value: Any) -> str | None:
    text = as_str(value)
    if not text:
        return None
    tag = slugify(text)
    if not tag:
        return None
    if tag in CLAIM_TYPES:
        return tag
    if tag in CLAIM_TYPE_SYNONYMS:
        return CLAIM_TYPE_SYNONYMS[tag]
    singular = singularise(tag)
    if singular in CLAIM_TYPES:
        return singular
    if singular in CLAIM_TYPE_SYNONYMS:
        return CLAIM_TYPE_SYNONYMS[singular]
    for claim_type in CLAIM_TYPES:
        if claim_type in tag:
            return claim_type
    return None


def infer_claim_type(text: str) -> str | None:
    """Last-resort classification when the model named no usable claim type."""
    for claim_type, pattern in CLAIM_TYPE_HINTS:
        if pattern.search(text):
            return claim_type
    return None


def claim_from_value(
    raw: Any, block: TextBlock, stats: TextStats
) -> list[dict[str, Any]]:
    """Normalise one block's `claim` field into zero or more claim rows.

    Handles the documented object, a list of objects, and the bare string some
    models answer with (a claim type name, or the claim text itself).
    """
    if raw is None or raw is False or raw == "" or raw == [] or raw == {}:
        return []
    if isinstance(raw, list):
        claims: list[dict[str, Any]] = []
        for item in raw:
            claims.extend(claim_from_value(item, block, stats))
        return claims
    if isinstance(raw, str):
        claim_type = normalise_claim_type(raw)
        text = block.content
        if claim_type is None:
            text = raw.strip()
            claim_type = infer_claim_type(text)
        if claim_type is None:
            stats.dropped_claims += 1
            LOG.warning(
                "Dropped string claim with unknown type (%s): %r",
                block.evidence_path,
                raw[:120],
            )
            return []
        return [
            {
                "claim_type": claim_type,
                "content": text,
                "domain_specific": None,
                "evidence_path": block.evidence_path,
            }
        ]

    if not isinstance(raw, dict):
        stats.dropped_claims += 1
        LOG.warning(
            "Dropped claim of type %s (%s)", type(raw).__name__, block.evidence_path
        )
        return []

    # Some models answer {"has_claim": false} or {"claim": null} for no claim.
    has_claim = raw.get("has_claim")
    if has_claim is not None and as_bool(has_claim) is False:
        return []

    content: str | None = None
    for key in CLAIM_CONTENT_KEY_ALIASES:
        value = as_str(raw.get(key))
        if value:
            content = value
            break

    claim_type: str | None = None
    for key in CLAIM_TYPE_KEY_ALIASES:
        if key not in raw:
            continue
        claim_type = normalise_claim_type(raw.get(key))
        if claim_type:
            break
    if claim_type is None and content:
        claim_type = infer_claim_type(content)
        if claim_type:
            LOG.warning(
                "Inferred claim_type=%r from text (%s); please verify",
                claim_type,
                block.evidence_path,
            )
    if claim_type is None:
        stats.dropped_claims += 1
        LOG.warning(
            "Dropped claim without a usable claim_type (%s): %r",
            block.evidence_path,
            str(raw)[:160],
        )
        return []

    if not content:
        # The claim lives in this block; fall back to the block's own text
        # rather than inventing wording.
        content = block.content
        LOG.warning(
            "Claim has no content (%s); using the block text", block.evidence_path
        )

    domain_specific = raw.get("domain_specific")
    if domain_specific is None:
        domain_specific = raw.get("details")

    return [
        {
            "claim_type": claim_type,
            "content": content,
            "domain_specific": sanitise_json(as_dict(domain_specific)),
            "evidence_path": block.evidence_path,
        }
    ]


def claim_key(row: dict[str, Any]) -> str:
    return " ".join(str(row.get("content", "")).lower().split())


# --------------------------------------------------------------------------- #
# Table row self-check
# --------------------------------------------------------------------------- #


def _markdown_data_rows(text: str) -> int | None:
    """Data rows of a markdown pipe table, excluding its header and separators."""
    body = [
        line
        for line in text.splitlines()
        if "|" in line
        and line.strip()
        and not all(
            MD_SEPARATOR_CELL_RE.match(cell.strip())
            for cell in line.strip().strip("|").split("|")
        )
    ]
    if not body:
        return None
    # The first surviving line is the header.
    return max(0, len(body) - 1)


def _html_data_rows(text: str) -> int | None:
    """Data rows of an HTML table, excluding its header row(s).

    A first row that groups columns with colspan means a two-level head (the
    sub-labels sit in the row beneath it); that is how MinerU writes the
    "BLEU" / "EN-DE EN-FR" style headers.
    """
    rows = HTML_ROW_BLOCK_RE.findall(text)
    if not rows:
        return None
    header = 0
    for row in rows[:3]:
        if "<th" in row.lower():
            header += 1
        else:
            break
    if not header:
        header = 2 if "colspan" in rows[0].lower() and len(rows) > 1 else 1
    return max(0, len(rows) - header)


def count_table_data_rows(table: str) -> int | None:
    """Best-effort count of the data rows a table prints; None if unrecognised.

    Heuristic on purpose: the number only feeds a warning, it is never used to
    accept or reject a record.
    """
    if not table.strip():
        return None
    if HTML_ROW_RE.search(table):
        return _html_data_rows(table)
    return _markdown_data_rows(table)


def check_table_rows(
    unit: TableUnit,
    record_count: int,
    *,
    answered_empty: bool = False,
    ledger: Ledger | None = None,
    raw_count: int | None = None,
    invalid_rows: int = 0,
    identity_missing: int = 0,
    duplicates: int = 0,
    conflicts: int = 0,
    covered_rows: int | None = None,
) -> dict[str, Any]:
    """Compare what the model emitted with the table's printed data rows.

    `record_count` is what was kept after identity dedupe.  The ledger supplies
    the denominator: rows with a numeric value in a metric column, excluding
    headers, group labels and blank rows.  A table with no metric column is a
    sample/theory table and is exempt.

    When a row's label names several metrics and each result cell prints that
    many numbers (``accuracy uniformity tolerance`` + ``79.75 3.86 0.04``),
    row coverage alone cannot see a partly read cell.  For those rows the check
    also compares `record_count` with the ledger's printed value count and
    reports `values_lost` on a shortfall.

    A shortfall is only a model row loss when every emitted record had a row
    identity.  A record the Python side could not tie to a printed row
    (`identity_missing`) or two records claiming the same row with different
    values (`row_conflict`) is a metadata problem, not a model omission; it is
    reported separately so `--resume` can re-read the table with the prompt
    that asks for `source_row`.
    """
    ledger = ledger or classify_table(unit.table)
    theoretical = bool(THEORETICAL_TABLE_RE.search(unit.table))
    data_rows = (
        count_table_data_rows(unit.table)
        if ledger.table_type in ("unparseable", "empty")
        or ledger.confidence == "ambiguous"
        else ledger.counts.get("data")
    )
    check: dict[str, Any] = {
        "version": 2,
        "table_data_rows": data_rows,
        "table_values": ledger.value_count,
        "multi_metric_rows": ledger.multi_metric_rows,
        "model_records": record_count,
        "raw_model_rows": raw_count,
        "covered_rows": covered_rows,
        "invalid_rows": invalid_rows,
        "identity_missing": identity_missing,
        "duplicates": duplicates,
        "conflicts": conflicts,
        "table_type": ledger.table_type,
        "row_source": "legacy" if ledger.confidence == "ambiguous" else "ledger",
        "theoretical": theoretical,
        "lost_rows": None,
        "lost_values": None,
        "loss_reason": None,
        "warned": False,
        "verdict": "complete",
    }
    if data_rows is None:
        check["reason"] = "row count not recognised"
        check["verdict"] = "unknown"
        return check

    if answered_empty and record_count == 0 and not identity_missing:
        check["reason"] = "the model read it and returned no records"
        check["verdict"] = "read_empty"
        return check

    if ledger.table_type in ("qualitative", "theory", "empty") or data_rows == 0:
        check["reason"] = f"{ledger.table_type} table, no data rows expected"
        check["verdict"] = "exempt"
        return check

    if conflicts:
        check["loss_reason"] = "row_conflict"
        check["verdict"] = "needs_review"
        check["warned"] = True
        check["reason"] = f"{conflicts} row(s) carry conflicting values"
        LOG.warning(
            "WARNING: 表格行身份冲突！%d 组同一行同一指标出现不同值 (%s)",
            conflicts,
            unit.evidence_path,
        )
        return check

    if identity_missing:
        check["loss_reason"] = "identity_missing"
        check["verdict"] = "identity_missing"
        check["warned"] = True
        check["reason"] = (
            f"{identity_missing} record(s) could not be tied to a printed row"
        )
        LOG.warning(
            "WARNING: 表格行身份缺失！%d 条记录没有 source_row 且无法匹配 (%s)",
            identity_missing,
            unit.evidence_path,
        )
        return check

    covered = record_count if covered_rows is None else covered_rows
    if covered < data_rows:
        check["lost_rows"] = data_rows - covered
        check["loss_reason"] = "rows_lost"
        check["verdict"] = "rows_lost"
        check["warned"] = True
        LOG.warning(
            "WARNING: 表格行数丢失！原表 %d 行，模型覆盖 %d 行 (%s)",
            data_rows,
            covered,
            unit.evidence_path,
        )
    elif (
        ledger.multi_metric_rows
        and ledger.value_count
        and record_count < ledger.value_count
    ):
        # Every printed row can be covered while a cell that holds several
        # metrics ("79.75 3.86 0.04") is only partly read.  Row coverage cannot
        # see this, so compare the kept records with the printed values.
        check["lost_values"] = ledger.value_count - record_count
        check["loss_reason"] = "values_lost"
        check["verdict"] = "values_lost"
        check["warned"] = True
        check["reason"] = (
            f"table prints {ledger.value_count} metric value(s) across "
            f"{ledger.multi_metric_rows} multi-metric row(s), "
            f"{record_count} stored"
        )
        LOG.warning(
            "WARNING: 表格指标值丢失！原表 %d 个值，模型覆盖 %d 个 (%s)",
            ledger.value_count,
            record_count,
            unit.evidence_path,
        )
    elif invalid_rows or duplicates:
        check["verdict"] = "complete_filtered"
        check["reason"] = (
            f"{invalid_rows} invalid row(s) and {duplicates} duplicate(s) "
            "filtered by row identity"
        )
    return check


def table_unit_loss(
    unit: TableUnit, report: dict[str, Any], dropped_rows: int
) -> dict[str, Any] | None:
    """Why this table added no usable rows, or None when it behaved.

    Four ways a table loses data, and they are worth telling apart because
    they call for different responses:

      * `call_failed` -- the call failed after every retry, so nothing was ever
        read.  Retrying the run is what fixes this.
      * `rows_unusable` -- the model returned rows and Python threw some away: a
        row with no `model_name` has no subject and a row with no number has no
        measurement (`normalise_experiment_row`).  The table was read and part
        of its content was lost, so only a better prompt or a narrower table
        helps.
      * `rows_lost` -- the model returned fewer records than the table visibly
        prints rows for, which is what `check_table_rows` already detects.
      * `values_lost` -- every printed row is covered but a multi-metric cell
        ("79.75 3.86 0.04") was only partly read.  Row coverage cannot see
        this; `check_table_rows` compares the kept records with the printed
        values for this case.

    A table the model read and found nothing in is *not* a loss.  Sample dumps,
    checklists and pure-theory tables carry no measurable value, and counting
    them as missing would bury the real gaps in noise.

    One entry per unit, so a loss count equals a number of tables.
    """
    error = report.get("error")
    check = report.get("row_check") or {}
    detail: list[str] = []
    if dropped_rows:
        detail.append(f"{dropped_rows} model row(s) unusable")
    if check.get("table_data_rows") is not None:
        detail.append(
            f"table prints {check['table_data_rows']} row(s), "
            f"{check.get('model_records', 0)} kept, "
            f"{check.get('raw_model_rows') if check.get('raw_model_rows') is not None else '?'} "
            "returned"
        )
    if check.get("identity_missing"):
        detail.append(f"{check['identity_missing']} row(s) without identity")
    if check.get("conflicts"):
        detail.append(f"{check['conflicts']} conflicting row(s)")
    if check.get("table_values") and check.get("multi_metric_rows"):
        detail.append(
            f"table prints {check['table_values']} value(s), "
            f"{check.get('model_records', 0)} stored"
        )
    joined = "; ".join(detail)

    if error:
        return unit_loss("table", unit.evidence_path, "call_failed", str(error))
    if dropped_rows:
        return unit_loss("table", unit.evidence_path, "rows_unusable", joined)
    if check.get("loss_reason") == "identity_missing":
        return unit_loss("table", unit.evidence_path, "identity_missing", joined)
    if check.get("loss_reason") == "row_conflict":
        return unit_loss("table", unit.evidence_path, "row_conflict", joined)
    if check.get("loss_reason") == "values_lost":
        return unit_loss("table", unit.evidence_path, "values_lost", joined)
    if check.get("warned"):
        return unit_loss("table", unit.evidence_path, "rows_lost", joined)
    return None


def row_warnings_from_reports(
    reports: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The row-count checks that fired, for the closing summary."""
    warnings = []
    for report in reports:
        check = report.get("row_check")
        if isinstance(check, dict) and check.get("warned"):
            warnings.append(
                {
                    "evidence_path": report.get("evidence_path"),
                    "table_data_rows": check.get("table_data_rows"),
                    "table_values": check.get("table_values"),
                    "model_records": check.get("model_records"),
                    "lost_rows": check.get("lost_rows"),
                    "lost_values": check.get("lost_values"),
                }
            )
    return warnings


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #


def extract_metadata(client: LLMClient, tree: dict[str, Any]) -> dict[str, Any]:
    tree_title = as_str(tree.get("title")) or ""
    front_matter = truncate(front_matter_text(tree), 4_000)
    abstract = truncate(
        section_text(tree, re.compile(r"\babstract\b", re.IGNORECASE)), 8_000
    )

    result = client.chat_json(
        METADATA_SYSTEM,
        metadata_prompt(tree_title, front_matter, abstract),
        expect="object",
    )

    title = as_str(result.get("title")) or tree_title
    abstract_out = as_str(result.get("abstract")) or abstract
    domain = normalise_domain(result.get("domain"))
    if domain is None:
        LOG.warning(
            "Invalid domain %r; falling back to 'ML' (please verify manually)",
            result.get("domain"),
        )
        domain = "ML"

    authors_raw = result.get("authors")
    authors = []
    if isinstance(authors_raw, list):
        for item in authors_raw:
            name = as_str(item)
            if name and name not in authors:
                authors.append(name)

    if not authors:
        # Deterministic fallback for MinerU front matter such as "**Jane Doe**".
        for name in re.findall(r"\*\*(.+?)\*\*", front_matter):
            name = re.sub(r"[∗*†‡]+", "", name).strip()
            if name and len(name) < 80 and name not in authors:
                authors.append(name)

    return {
        "title": title,
        "authors": authors,
        "abstract": abstract_out,
        "domain": domain,
        "method_tags": normalise_method_tags(result.get("method_tags")),
    }


def resolve_table_row(
    raw_row: Any, ledger: Ledger
) -> tuple[str, str | None]:
    """Tie one model record to a printed row.

    Returns ("data", row_key), ("invalid", None) for a header/group/blank row,
    or ("unknown", None) when the record cannot be tied to a row.  "unknown"
    is deliberately not an error at this point: the record is kept and counted
    as identity_missing, and the next run asks the model for `source_row`.
    """
    if not isinstance(raw_row, dict):
        return "unknown", None

    source = as_str(raw_row.get("source_row"))
    source_norm = normalise_row(source) if source else ""
    if source_norm:
        for ref in ledger.data_rows:
            identity_norm = normalise_row(ref.get("identity") or "")
            signature_norm = normalise_row(ref.get("signature") or "")
            if source_norm == identity_norm or (
                signature_norm and source_norm in signature_norm
            ):
                return "data", str(ref.get("signature") or ref.get("identity") or source)

        for row in ledger.rows:
            row_norm = normalise_row(" ".join(cell.text for cell in row.cells))
            if row_norm and (
                source_norm in row_norm or row_norm in source_norm
            ):
                # The model gave a real printed row, but it is a header/group/
                # blank row: this record is not a result row.
                return "invalid", None
        return "unknown", None

    # No source_row: the value can still identify the row when it is unique.
    metric = normalise_row(as_str(raw_row.get("metric")) or "")
    value = normalise_row(str(raw_row.get("value", "")))
    if metric and value:
        matches: dict[int, dict[str, Any]] = {}
        for ref in ledger.data_rows:
            for item in ref.get("metrics") or []:
                if (
                    normalise_row(str(item.get("header") or "")) == metric
                    and normalise_row(str(item.get("value") or "")) == value
                ):
                    matches[id(ref)] = ref
                    break
        if len(matches) == 1:
            ref = next(iter(matches.values()))
            return "data", str(ref.get("signature") or ref.get("identity") or "")
    return "unknown", None


def extract_experiments(
    client: LLMClient,
    tree: dict[str, Any],
    args: argparse.Namespace,
    resume: ResumeState | None = None,
    journal: Journal | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Stats]:
    """Run one isolated LLM call per table, then apply Python-only repairs.

    Returns the rows, the per-table reports and the counters.  The counters and
    the reports leave the stage because the run has to be able to say, after
    the rows are committed, which tables did not survive -- see
    `build_extraction_report`.

    A table whose call fails after every retry is skipped and reported; the
    rest of the paper is still extracted.  If *every* table fails the run is
    aborted, because that means the API is unusable -- and an empty result
    would otherwise be indistinguishable from a paper that reports no
    experiments at all.

    A paper with no table at all is not that case: the stage returns no rows
    without making a single call and without aborting, so a purely theoretical
    paper proceeds to its text stage normally.  The abort test is therefore
    `units and every unit failed`, never `no rows came back`.

    With `resume`, tables whose evidence path the database already holds are
    dropped before the first call.  Only the tables left over count towards
    the abort rule above, so a resumed run that has nothing left to do
    finishes cleanly instead of looking like a dead API.

    With `--concurrency > 1` the per-table calls run in parallel; their
    answers are still processed in the original order, so rows, reports and
    the journal stay deterministic.
    """
    units = build_table_units(tree)
    paper_title = as_str(tree.get("title")) or ""
    stats = Stats()

    total_units = len(units)
    if resume is not None:
        # A table is skipped when its rows are all in -- and read again when
        # the last report says they are not.  The path is present in both
        # cases, so the report is the only thing that can tell them apart.
        partial = resume.partial_paths
        exhausted = resume.exhausted_paths
        wanted = [
            unit
            for unit in units
            if unit.evidence_path not in resume.experiment_paths
            or unit.evidence_path in partial
        ]
        units = [unit for unit in wanted if unit.evidence_path not in exhausted]
        stats.skipped_resume = total_units - len(units)
        stats.exhausted = len(wanted) - len(units)
        stats.reread = sum(
            1 for unit in units if unit.evidence_path in resume.experiment_paths
        )
        LOG.info(
            "Resume: %d of %d table(s) already stored (database or journal; "
            "%d of them stored incompletely and read again); %d left to extract",
            stats.skipped_resume,
            total_units,
            stats.reread,
            len(units),
        )
        if stats.exhausted:
            LOG.warning(
                "%d table(s) have already been read %d times and are not "
                "retried; --replace re-extracts the whole paper if they are "
                "still needed",
                stats.exhausted,
                MAX_UNIT_ATTEMPTS,
            )

    if not units:
        LOG.info(
            "Experiments: no table to extract (%d in the tree, %d skipped on "
            "resume); the stage is skipped without a call and with 0 rows",
            total_units,
            stats.skipped_resume,
        )
        return [], [], stats

    LOG.info("Experiment sources: %d table(s); prose is excluded", len(units))

    rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    last_table_error: Exception | None = None

    def call_table(index: int) -> dict[str, Any]:
        unit = units[index]
        LOG.info(
            "[%d/%d] %s, block %d (%d chars; caption candidates: %d)",
            index + 1,
            len(units),
            unit.sec_title,
            unit.block_index,
            len(unit.table),
            len(unit.captions),
        )
        return client.chat_json(
            TABLE_SYSTEM,
            table_prompt(unit, paper_title, args.max_chars),
            expect="table",
        )

    call_workers = max(
        1,
        min(int(getattr(args, "concurrency", 1) or 1), MAX_CALL_CONCURRENCY),
    )
    if call_workers > 1 and len(units) > 1:
        LOG.info(
            "Table calls: %d unit(s), %d at a time",
            len(units),
            min(call_workers, len(units)),
        )
    calls = _call_many(call_table, len(units), call_workers)

    for position, unit in enumerate(units, start=1):
        report: dict[str, Any] = {
            "evidence_path": unit.evidence_path,
            "sec_title": unit.sec_title,
            "captions": list(unit.captions) or None,
            "caption_used": None,
            "table_chars": len(unit.table),
            "group_id": None,
            "record_count": 0,
            "embedded_metric_records": 0,
            "sibling_rows_synchronised": 0,
            "special_rules_report": None,
            "fill": None,
            "fill_metrics": None,
            "row_check": None,
            "error": None,
        }

        try:
            raw, call_error = calls[position - 1]
            if call_error is not None:
                raise call_error
        except LLMError as exc:
            stats.failed_tables += 1
            last_table_error = exc
            report["error"] = str(exc)
            reports.append(report)
            # Recorded here rather than after the answer is processed: this
            # branch skips the rest of the loop body, so a failed call would
            # otherwise leave no entry at all -- the paper would report itself
            # complete with a table missing, which is the whole thing the
            # report exists to prevent.
            loss = table_unit_loss(unit, report, 0)
            if loss is not None:
                stats.lost.append(loss)
            LOG.error(
                "Table %d/%d failed after every retry, skipping it: %s",
                position,
                len(units),
                exc,
            )
            continue

        group_id = str(uuid.uuid4())
        report["group_id"] = group_id

        # Which candidate the model treated as the caption.  Kept for
        # traceability, and checked against the candidates it was given so a
        # paraphrased or invented caption is visible in the log.
        chosen = raw.get("caption_used")
        if isinstance(chosen, str) and chosen.strip():
            chosen = " ".join(chosen.split())
            report["caption_used"] = chosen
            if not any(
                chosen in " ".join(candidate.split())
                for candidate in unit.captions
            ):
                LOG.warning(
                    "Model chose a caption that is not one of the candidates "
                    "(%s): %r",
                    unit.evidence_path,
                    chosen[:120],
                )

        # Only ambiguous tables are worth a line of their own; a table with a
        # single candidate has nothing to choose between.
        if len(unit.captions) == 2:
            LOG.info(
                "Table %d/%d caption chosen: %r",
                position,
                len(units),
                report["caption_used"] or "(none)",
            )

        raw_records = raw.get("records")
        # An explicitly empty array is the model saying "I read this table and
        # there is nothing measurable in it" -- which the prompt asks for, in as
        # many words.  That verdict outranks the row-count heuristic below: the
        # heuristic sees rows printed and no records stored and calls it a gap,
        # while sample dumps, checklists and pure-theory tables are exactly
        # that shape.  A *missing* records key is not the same answer -- the
        # model failed to answer in the expected shape -- so it stays a gap.
        answered_empty = isinstance(raw_records, list) and not raw_records
        if not isinstance(raw_records, list):
            LOG.warning(
                "Model returned no 'records' array for %s (keys: %s)",
                unit.evidence_path,
                sorted(raw),
            )
            raw_records = []

        ledger = classify_table(unit.table)
        group_rows: list[dict[str, Any]] = []
        embedded_total = 0
        dropped_here = 0
        invalid_here = 0
        identity_missing_here = 0
        for raw_row in raw_records:
            kind, row_key = resolve_table_row(raw_row, ledger)
            if kind == "invalid":
                invalid_here += 1
                continue
            if kind == "data" and row_key and isinstance(raw_row, dict):
                raw_row = dict(raw_row)
                raw_row["source_row"] = row_key
            elif kind == "unknown":
                identity_missing_here += 1
            record = normalise_experiment_row(raw_row, unit, group_id)
            embedded = embedded_metric_records(raw_row, unit, group_id)
            if record is not None:
                group_rows.append(record)
            group_rows.extend(embedded)
            embedded_total += len(embedded)
            if record is None and not embedded:
                stats.dropped += 1
                dropped_here += 1

        report["embedded_metric_records"] = embedded_total
        report["sibling_rows_synchronised"] = synchronise_row_metadata(group_rows)

        rules = normalise_special_rules(raw.get("special_rules_report"))
        report["special_rules_report"] = rules

        # Rule 4: the report decides whether Python is allowed to fill blanks.
        # Hyperparameters and intrinsic metrics are filled on separate rules:
        # the global flag covers configuration cells, the per-column report
        # covers architecture attributes such as params or FLOPs.
        if should_fill(rules):
            report["fill"] = fill_missing_values(group_rows, rules["base_model_name"])
            stats.filled_rows += report["fill"]["records_filled"]
        else:
            report["fill"] = {
                "triggered": False,
                "reason": "blanks do not mean 'inherit base' (or no blank cells)",
            }
        report["fill_metrics"] = fill_inherited_metrics(group_rows, rules)
        stats.inherited_metric_rows += report["fill_metrics"]["records_filled"]

        # Dedupe by printed-row identity, not by field values.  Two printed
        # rows may carry the same number (14.2, PeCo) and are still two rows;
        # only the same (row, metric, dataset) is a duplicate.  A record whose
        # row identity is missing is kept and reported, never dropped blindly.
        kept = 0
        kept_rows: list[dict[str, Any]] = []
        seen_rows: dict[tuple[Any, ...], Any] = {}
        deduped_here = 0
        conflicts_here = 0
        covered: set[str] = set()
        for record in group_rows:
            domain = record.get("domain_specific")
            row_key = (
                str(domain.get("row_key"))
                if isinstance(domain, dict) and domain.get("row_key")
                else ""
            )
            column_key = (
                str(domain.get("column_key"))
                if isinstance(domain, dict) and domain.get("column_key")
                else ""
            )
            if row_key:
                key = (
                    unit.evidence_path,
                    row_key,
                    record.get("model_name"),
                    column_key,
                    record.get("metric"),
                    record.get("dataset"),
                )
                if key in seen_rows:
                    if not args.keep_duplicates:
                        if seen_rows[key] == record.get("value"):
                            stats.deduped += 1
                            deduped_here += 1
                            continue
                        conflicts_here += 1
                        merged = dict(domain or {})
                        merged["row_conflict"] = True
                        record["domain_specific"] = merged
                else:
                    seen_rows[key] = record.get("value")
            rows.append(record)
            kept_rows.append(record)
            kept += 1
            if row_key:
                covered.add(row_key)

        report["record_count"] = kept
        report["row_check"] = check_table_rows(
            unit,
            kept,
            answered_empty=answered_empty,
            ledger=ledger,
            raw_count=len(raw_records),
            invalid_rows=invalid_here,
            identity_missing=identity_missing_here,
            duplicates=deduped_here,
            conflicts=conflicts_here,
            covered_rows=len(covered),
        )
        if report["row_check"]["warned"]:
            stats.row_warnings += 1
        stats.invalid_rows += invalid_here
        stats.identity_missing += identity_missing_here
        stats.row_conflicts += conflicts_here
        if answered_empty:
            stats.empty_paths.append(unit.evidence_path)
            printed = report["row_check"]["table_data_rows"]
            if printed is not None and printed >= SUSPICIOUS_EMPTY_ROWS:
                # The model's verdict stands -- the ledger is not allowed to
                # contradict it -- but a table this large answering with
                # nothing is worth a line in the log.
                stats.suspicious_empty += 1
                LOG.warning(
                    "Empty answer for %s, which prints %d rows; taken as "
                    "'nothing measurable here' -- worth a look if its numbers "
                    "matter",
                    unit.evidence_path,
                    printed,
                )
        reports.append(report)
        if journal is not None:
            journal.table(unit.evidence_path, kept_rows, report, answered_empty)

        loss = table_unit_loss(unit, report, dropped_here)
        if loss is not None:
            stats.lost.append(loss)

        if not group_rows:
            stats.empty_tables += 1
            LOG.info("    -> 0 records (theoretical table or no concrete numbers)")
        else:
            LOG.info(
                "    -> %d records (group %s) | blanks=%s inherit=%s base=%r "
                "| intrinsic restored=%d",
                kept,
                group_id,
                rules["has_blank_cells"],
                rules["blanks_inherit_base"],
                rules["base_model_name"],
                report["fill_metrics"]["records_filled"],
            )
            if rules["columns_traversed"]:
                LOG.info(
                    "    columns traversed: %s", ", ".join(rules["columns_traversed"])
                )
            for rule in rules["column_blank_rules"]:
                LOG.info(
                    "    column %r: %s -> %s",
                    rule["column"],
                    rule["kind"],
                    rule["blank_meaning"],
                )

    if units and stats.failed_tables == len(units):
        if resume is None:
            raise APIUnavailableError(
                f"all {len(units)} table call(s) failed, the model API is "
                f"unusable -- aborting (last error: {last_table_error})"
            )
        # A resume is topping up rows that already exist, so a stage-wide
        # failure cannot leave an empty paper behind: it just has nothing to
        # add.  Recorded rather than aborted, because the record is what stops
        # the same failure being paid for again -- and because a resume with
        # one unit left is the common case, where "every call failed" is one
        # call.  `run_pipeline` still reports it as an unusable API through the
        # exit code, once the report is safely written.
        LOG.error(
            "Every table call failed (%d); the failure is recorded and the "
            "existing rows are left alone",
            len(units),
        )

    LOG.info(
        "Experiments: %d rows from %d tables "
        "(%d empty, %d failed, %d dropped, %d duplicates, %d invalid, "
        "%d identity-missing, %d conflicts, "
        "%d rows filled, %d intrinsic metrics restored, %d skipped on resume, "
        "%d row-count warning(s))",
        len(rows),
        len(units),
        stats.empty_tables,
        stats.failed_tables,
        stats.dropped,
        stats.deduped,
        stats.invalid_rows,
        stats.identity_missing,
        stats.row_conflicts,
        stats.filled_rows,
        stats.inherited_metric_rows,
        stats.skipped_resume,
        stats.row_warnings,
    )
    return rows, reports, stats


def chunk_text_blocks(
    blocks: Sequence[TextBlock], batch_size: int
) -> list[list[TextBlock]]:
    return [
        list(blocks[start : start + batch_size])
        for start in range(0, len(blocks), batch_size)
    ]


def match_element(
    element: dict[str, Any], batch: Sequence[TextBlock], used: set[int]
) -> int | None:
    """Resolve a model element back to a block in the batch.

    The id we printed is tried first, then an exact/near-exact content match,
    which rescues answers that echoed a different numbering.
    """
    raw_id = None
    for key in BLOCK_ID_KEY_ALIASES:
        if key in element:
            raw_id = as_int(element.get(key))
            if raw_id is not None:
                break
    if raw_id is not None and 1 <= raw_id <= len(batch):
        index = raw_id - 1
        if index not in used:
            return index

    content = None
    for key in ("content", "text"):
        content = as_str(element.get(key))
        if content:
            break
    if content:
        needle = " ".join(content.split())[:120]
        for index, block in enumerate(batch):
            if index in used:
                continue
            if " ".join(block.content.split())[:120] == needle:
                return index

    if raw_id is not None and 0 <= raw_id < len(batch) and raw_id not in used:
        # Zero-based numbering.
        return raw_id
    return None


def text_rows_for_block(
    block: TextBlock,
    element: dict[str, Any],
    chunk_types: list[str],
    stats: TextStats,
    seen_claims: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Fan one answered block out into its claim rows and its chunk row."""
    echoed = as_str(element.get("content"))
    if echoed and " ".join(echoed.split()) != " ".join(block.content.split()):
        stats.content_mismatches += 1
        LOG.debug(
            "Model rewrote the text of %s; the original is stored",
            block.evidence_path,
        )

    chunk_row: dict[str, Any] | None = None
    if chunk_types:
        chunk_row = {
            "sec_title": block.sec_title,
            "content": block.content,
            "evidence_path": block.evidence_path,
            "chunk_types": chunk_types,
        }
    else:
        stats.unlabeled_blocks += 1
        LOG.warning(
            "No usable chunk_types for %s; the chunk is dropped",
            block.evidence_path,
        )
        stats.lost.append(
            unit_loss(
                "text",
                block.evidence_path,
                "unlabeled",
                "the model returned no usable chunk_types for it",
            )
        )

    claim_rows: list[dict[str, Any]] = []
    for claim in claim_from_value(_first_present(element, ("claim",)), block, stats):
        key = claim_key(claim)
        if key in seen_claims:
            stats.duplicate_claims += 1
            continue
        seen_claims.add(key)
        claim_rows.append(claim)
    return claim_rows, chunk_row


def extract_text_layer(
    client: LLMClient,
    tree: dict[str, Any],
    args: argparse.Namespace,
    resume: ResumeState | None = None,
    journal: Journal | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], TextStats]:
    """Label and claim-extract every prose block, then build the insert rows.

    One LLM call per batch of `--batch-size` blocks does both jobs, and the
    answer is fanned out into the two in-memory lists: every block becomes a
    text chunk, and every block carrying a claim becomes a claim row as well.

    Equation blocks are handled before any of that and never reach the model:
    `build_equation_blocks` copies their LaTeX out in Python and they are
    forced to the `formula_latex` label, so they cost no call, carry no claim
    and their content is stored exactly as the tree printed it.  They join the
    text chunks for embedding and storage.

    A batch whose call fails after every retry contributes nothing: its blocks
    are dropped outright rather than stored under a placeholder label, so a
    dead or unreachable API cannot fill the tables with junk.  A block the
    model answered without usable labels is dropped the same way.  If *every*
    batch fails the run is aborted, because that means the API is down rather
    than that a few blocks were awkward.

    With `resume`, a block whose evidence path the database already holds is
    dropped before the first call: both its chunk and its claim are in there,
    so re-sending it would only buy a duplicate.  Equations are filtered the
    same way, so a resumed run does not re-insert them either.  Only the blocks
    left over are batched and count towards the abort rule above.

    The chunk labels come from `--vocab`, which is read once and shown to the
    model with every batch.  Labels are resolved as each batch is answered, so
    a word coined in one batch is part of the vocabulary of the next, and the
    file is saved whenever it has grown.

    `--concurrency` fetches batches in waves: calls within a wave run
    together, then the answers are fanned out in document order.  A wave sees
    the vocabulary as it stood when the wave started, and the next wave sees
    the labels the previous one coined.  `--concurrency 1` is the original
    batch-by-batch behaviour.
    """
    stats = TextStats()
    blocks = build_text_blocks(tree, args.min_chars, args.include_preamble, stats)
    equations = build_equation_blocks(tree, args.include_preamble, stats)

    total_blocks = len(blocks)
    total_equations = len(equations)
    if resume is not None:
        exhausted = resume.exhausted_paths
        missing = [block for block in blocks if block.evidence_path not in resume.text_paths]
        # A block the model has already failed on twice is left alone: the
        # third read would return the same answer for the same price.  It stays
        # in the report, and the log names it.
        blocks = [block for block in missing if block.evidence_path not in exhausted]
        stats.exhausted = len(missing) - len(blocks)
        stats.skipped_resume = total_blocks - len(missing)
        # Equations are exempt from the ceiling: copying one costs no call and
        # cannot fail, so there is nothing to protect against.
        equations = [
            block for block in equations if block.evidence_path not in resume.text_paths
        ]
        stats.equations_skipped_resume = total_equations - len(equations)
        LOG.info(
            "Resume: %d of %d text block(s) and %d of %d equation(s) already "
            "stored (database or journal); %d text block(s) left to label and "
            "%d equation(s) left to copy",
            stats.skipped_resume,
            total_blocks,
            stats.equations_skipped_resume,
            total_equations,
            len(blocks),
            len(equations),
        )
        if stats.exhausted:
            LOG.warning(
                "%d text block(s) have already been read %d times and are not "
                "retried; --replace re-extracts the whole paper if they are "
                "still needed",
                stats.exhausted,
                MAX_UNIT_ATTEMPTS,
            )

    stats.blocks = len(blocks)
    LOG.info(
        "Text blocks: %d to process (%d preamble, %d boilerplate, %d caption, "
        "%d too-short and %d already-stored block(s) skipped); %d equation(s) "
        "to copy in Python (%d already stored, no model call)",
        len(blocks),
        stats.skipped_preamble,
        stats.skipped_boilerplate,
        stats.skipped_caption,
        stats.skipped_short,
        stats.skipped_resume,
        len(equations),
        stats.equations_skipped_resume,
    )

    paper_title = as_str(tree.get("title")) or ""
    batches = chunk_text_blocks(blocks, args.batch_size)
    stats.batches = len(batches)

    # Loaded once per run and handed to every batch prompt: a label coined in
    # batch 1 is offered to the model in batch 2, and a label the model reuses
    # is recognised as an existing word rather than added a second time.
    vocab = load_chunk_vocabulary(args.vocab)
    vocab_save_failed = False

    claims_to_insert: list[dict[str, Any]] = []
    text_chunks_to_insert: list[dict[str, Any]] = [
        equation_chunk(block) for block in equations
    ]
    seen_claims: set[str] = set()

    parsed: dict[int, dict[str, Any]] = {}
    labels: dict[int, list[str]] = {}
    failed_blocks: set[int] = set()
    last_batch_error: Exception | None = None

    batch_meta: list[tuple[int, int, list[Any]]] = []
    cursor = 0
    for position, batch in enumerate(batches, start=1):
        batch_meta.append((position, cursor, batch))
        cursor += len(batch)

    call_workers = max(
        1,
        min(int(getattr(args, "concurrency", 1) or 1), MAX_CALL_CONCURRENCY),
    )
    if call_workers > 1 and len(batch_meta) > 1:
        LOG.info(
            "Text calls: %d batch(es), %d at a time",
            len(batch_meta),
            min(call_workers, len(batch_meta)),
        )

    def iter_batch_results():
        # Calls within a wave share the vocabulary as it stands when the wave
        # starts; the sequential pass updates it before the next wave's
        # prompts are built. With --concurrency 1 this is exactly the old
        # batch-by-batch behaviour.
        for wave_start in range(0, len(batch_meta), call_workers):
            wave = batch_meta[wave_start : wave_start + call_workers]

            def call_batch(local: int) -> list[Any]:
                position, _start, batch = wave[local]
                LOG.info(
                    "[%d/%d] %d block(s): %s ... %s",
                    position,
                    len(batches),
                    len(batch),
                    batch[0].evidence_path,
                    batch[-1].evidence_path,
                )
                return client.chat_json(
                    UNIFIED_TEXT_SYSTEM,
                    unified_text_prompt(
                        batch, paper_title, args.text_max_chars, vocab
                    ),
                    expect="array",
                )

            results = _call_many(call_batch, len(wave), call_workers)
            for local, (position, batch_start, batch) in enumerate(wave):
                raw_elements, call_error = results[local]
                yield position, batch_start, batch, raw_elements, call_error
            if (
                args.llm_sleep > 0
                and wave_start + call_workers < len(batch_meta)
            ):
                time.sleep(args.llm_sleep)

    for (
        position,
        batch_start,
        batch,
        raw_elements,
        call_error,
    ) in iter_batch_results():
        if call_error is not None:
            exc = call_error
            stats.failed_batches += 1
            last_batch_error = exc
            failed_blocks.update(range(batch_start, batch_start + len(batch)))
            for block in batch:
                stats.lost.append(
                    unit_loss(
                        "text",
                        block.evidence_path,
                        "batch_failed",
                        "the batch holding it failed after every retry",
                    )
                )
            LOG.error(
                "Batch %d/%d failed after every retry; dropping its %d block(s): %s",
                position,
                len(batches),
                len(batch),
                exc,
            )
            continue

        used: set[int] = set()
        for element in raw_elements:
            if not isinstance(element, dict):
                stats.stray_elements += 1
                LOG.warning("Ignoring non-object element in batch %d: %r",
                            position, str(element)[:120])
                continue
            index = match_element(element, batch, used)
            if index is None:
                stats.stray_elements += 1
                LOG.warning(
                    "Batch %d: element does not match any block (block_index=%r)",
                    position,
                    element.get("block_index"),
                )
                continue
            used.add(index)
            parsed[batch_start + index] = element
            # Resolved here, not in the fan-out below, so that a label coined
            # in this batch is in the vocabulary of the next batch's prompt.
            labels[batch_start + index] = normalise_chunk_types(
                _first_present(element, CHUNK_TYPE_KEY_ALIASES), vocab
            )

        if len(used) < len(batch):
            LOG.warning(
                "Batch %d: model answered for %d of %d block(s); the unanswered "
                "one(s) will be dropped",
                position,
                len(used),
                len(batch),
            )
        LOG.info("    -> %d element(s) matched", len(used))

        # Fan the batch out immediately: the journal is only useful if the row
        # is final before the next call starts.
        for local_index, block in enumerate(batch):
            index = batch_start + local_index
            element = parsed.get(index)
            if element is None:
                stats.unanswered_blocks += 1
                LOG.warning(
                    "No answer for %s; the block is dropped rather than stored "
                    "with a placeholder label",
                    block.evidence_path,
                )
                stats.lost.append(
                    unit_loss(
                        "text",
                        block.evidence_path,
                        "unanswered",
                        "the model answered about other blocks in the batch only",
                    )
                )
                continue
            claim_rows, chunk_row = text_rows_for_block(
                block, element, labels.get(index) or [], stats, seen_claims
            )
            claims_to_insert.extend(claim_rows)
            if chunk_row is not None:
                text_chunks_to_insert.append(chunk_row)
            if journal is not None and (claim_rows or chunk_row is not None):
                journal.text(block.evidence_path, claim_rows, chunk_row)

        # Persisted after every batch: a run that dies halfway keeps the labels
        # it has already learned instead of coining them again next time.
        if vocab.dirty and not vocab_save_failed:
            try:
                vocab.save()
            except OSError as exc:
                vocab_save_failed = True
                LOG.warning(
                    "Cannot save the chunk vocabulary to %s: %s; new labels "
                    "are used for the rest of this run but not persisted",
                    vocab.path,
                    exc,
                )

    stats.blocks_lost_to_failed_batches = len(failed_blocks)
    if stats.batches and stats.failed_batches == stats.batches:
        if resume is None:
            raise APIUnavailableError(
                f"all {stats.batches} text batch(es) failed, the model API is "
                f"unusable -- aborting (last error: {last_batch_error})"
            )
        # Same reasoning as the table stage: a resume adds to rows that are
        # already there, so a stage-wide failure leaves a record instead of
        # abandoning the run.  The exit code still says the API looked dead.
        LOG.error(
            "Every text batch failed (%d); the failures are recorded and the "
            "existing rows are left alone",
            stats.batches,
        )

    # Every block was fanned out as its batch returned; nothing is left to
    # build here.
    stats.claims = len(claims_to_insert)
    LOG.info(
        "Text layer: %d chunk(s) and %d claim(s) kept "
        "(%d equation(s) copied in Python; %d block(s) already stored, "
        "%d dropped in %d failed batch(es), "
        "%d unanswered, %d unlabelled, %d duplicate claim(s), %d invalid "
        "claim(s); %d stray element(s), %d rewritten block(s))",
        len(text_chunks_to_insert),
        len(claims_to_insert),
        len(equations),
        stats.skipped_resume,
        stats.blocks_lost_to_failed_batches,
        stats.failed_batches,
        stats.unanswered_blocks,
        stats.unlabeled_blocks,
        stats.duplicate_claims,
        stats.dropped_claims,
        stats.stray_elements,
        stats.content_mismatches,
    )
    if vocab.added:
        LOG.info(
            "Chunk vocabulary: %d label(s), %d new this run: %s",
            len(vocab.types),
            len(vocab.added),
            ", ".join(vocab.added),
        )
    else:
        LOG.info(
            "Chunk vocabulary: %d label(s), none added (%d label(s) folded "
            "onto an existing word)",
            len(vocab.types),
            vocab.mapped,
        )
    return claims_to_insert, text_chunks_to_insert, stats


def _first_present(source: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if key in source:
            return source[key]
    return None


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


def _response_error(response: Any) -> str | None:
    status = getattr(response, "status_code", None)
    if status == 200:
        return None
    code = getattr(response, "code", "") or ""
    message = getattr(response, "message", "") or ""
    return f"status_code={status} code={code!r} message={message!r}"


def _extract_embeddings(response: Any, expected: int) -> list[list[float]]:
    output = getattr(response, "output", None) or {}
    items = output.get("embeddings") if isinstance(output, dict) else None
    if not items:
        raise RuntimeError(f"API response has no embeddings: {output!r}")
    ordered = sorted(items, key=lambda item: item.get("text_index", 0))
    if len(ordered) != expected:
        raise RuntimeError(f"expected {expected} embeddings, got {len(ordered)}")
    return [item["embedding"] for item in ordered]


def embed_batch(texts: Sequence[str], model: str, api_key: str) -> list[list[float]] | None:
    """Embed one batch, retrying transient errors.  None if it keeps failing."""
    last_error = ""
    for attempt in range(EMBED_RETRIES + 1):
        try:
            response = dashscope.TextEmbedding.call(
                model=model, input=list(texts), api_key=api_key
            )
        except Exception as exc:  # network errors, SDK errors
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            error = _response_error(response)
            if error is None:
                try:
                    return _extract_embeddings(response, len(texts))
                except Exception as exc:
                    last_error = str(exc)
            else:
                last_error = error

        if attempt < EMBED_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))

    LOG.warning("embedding batch of %d failed: %s", len(texts), last_error)
    return None


def embed_all(
    texts: Sequence[str], model: str, api_key: str, batch_size: int, max_chars: int
) -> list[list[float] | None]:
    """Embed every text in order; failed entries come back as None.

    Text is truncated to `max_chars` for the API call only -- the untruncated
    text is what gets stored.
    """
    results: list[list[float] | None] = [None] * len(texts)
    payloads = [text[:max_chars] if len(text) > max_chars else text for text in texts]
    truncated = sum(1 for text, payload in zip(texts, payloads) if len(payload) < len(text))
    if truncated:
        LOG.info("Truncated %d text(s) to %d chars for embedding", truncated, max_chars)

    for start in range(0, len(payloads), batch_size):
        window = payloads[start : start + batch_size]
        LOG.info("  embedding %d-%d of %d ...", start + 1, start + len(window), len(payloads))
        vectors = embed_batch(window, model, api_key)
        if vectors is not None:
            for offset, vector in enumerate(vectors):
                results[start + offset] = vector
            continue

        # A whole batch failed: retry each text alone so one bad text cannot
        # sink its neighbours.
        for offset, payload in enumerate(window):
            single = embed_batch([payload], model, api_key)
            if single is not None:
                results[start + offset] = single[0]
    return results


def embed_rows(
    claims: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    model: str,
    api_key: str,
    batch_size: int,
    max_chars: int,
    dimension: int,
) -> tuple[int, int]:
    """Embed claims and chunks in one pass and bind each vector to its row.

    Returns (embedded_rows, missing_rows).  A vector of the wrong dimension is
    treated as missing rather than stored.
    """
    all_rows = list(claims) + list(chunks)
    if not all_rows:
        LOG.info("Nothing to embed")
        return 0, 0

    LOG.info(
        "Embedding %d text(s) (%d claim(s) + %d chunk(s)) with %s ...",
        len(all_rows),
        len(claims),
        len(chunks),
        model,
    )
    vectors = embed_all(
        [row["content"] for row in all_rows], model, api_key, batch_size, max_chars
    )

    embedded = 0
    for row, vector in zip(all_rows, vectors):
        if vector is not None and len(vector) != dimension:
            LOG.warning(
                "Dropping a %d-d vector for %s (expected %d-d)",
                len(vector),
                row["evidence_path"],
                dimension,
            )
            vector = None
        row["embedding"] = vector
        if vector is not None:
            embedded += 1

    missing = len(all_rows) - embedded
    if missing:
        LOG.warning("%d row(s) will be inserted with embedding=NULL", missing)
    return embedded, missing


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #

PAPER_INSERT_SQL = """
    INSERT INTO papers (
        user_id, title, authors, abstract, domain, method_tags, content_tree, status
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    RETURNING id
"""

EXPERIMENT_INSERT_SQL = """
    INSERT INTO experiments (
        paper_id, exp_group_id, task, dataset, model_name, metric, value,
        hyperparams, is_ours, domain_specific, evidence_path
    ) VALUES %s
"""

CLAIM_INSERT_SQL = """
    INSERT INTO claims (
        paper_id, claim_type, content, embedding, domain_specific, evidence_path
    ) VALUES %s
"""

CHUNK_INSERT_SQL = """
    INSERT INTO text_chunks (
        paper_id, sec_title, content, embedding, evidence_path, chunk_types
    ) VALUES %s
"""

# init.sql constrains claim_type to the original four values; "plan" is an
# addition of this pipeline, so the constraint has to be widened once per
# database.  Kept here so the script can print the exact statement to run.
CLAIM_TYPE_MIGRATION_SQL = """
ALTER TABLE claims DROP CONSTRAINT IF EXISTS claims_claim_type_check;
ALTER TABLE claims ADD CONSTRAINT claims_claim_type_check
    CHECK (claim_type IN ('contribution', 'limitation', 'assumption', 'position', 'plan'));
""".strip()


def as_jsonb(value: Any) -> Any:
    """Wrap a Python value for a JSONB column, preserving None as SQL NULL.

    Strings stay JSON strings: `evidence_path` is a plain string such as
    "Section: 5.4 Regularization, Block Index: 1", so it lands in JSONB as a
    JSON string value rather than SQL text.
    """
    return None if value is None else Json(value)


def to_pgvector(vector: Sequence[float] | None, dimension: int) -> str | None:
    """Convert a Python list to pgvector's text literal: '[0.1,0.2,...]'."""
    if vector is None:
        return None
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != dimension:
        raise ValueError(f"expected a {dimension}-d vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vector contains NaN or infinity")
    return "[" + ",".join(repr(float(x)) for x in arr) + "]"


def claim_type_check_allows_plan(conn: PgConnection) -> bool | None:
    """True/False when the claims.claim_type CHECK constraint can be inspected.

    None means no such constraint was found, which is not an error: a database
    created from a schema where the CHECK was already widened has none.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON t.oid = c.conrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            WHERE t.relname = 'claims'
              AND n.nspname = current_schema()
              AND c.contype = 'c'
              AND pg_get_constraintdef(c.oid) LIKE '%claim_type%'
            """
        )
        definitions = [row[0] for row in cur.fetchall()]
    if not definitions:
        return None
    return all("'plan'" in definition for definition in definitions)


def preflight_schema(conn: PgConnection) -> None:
    """Fail before any API call when the database cannot take these rows."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = current_schema()
              AND table_name IN ('papers', 'experiments', 'claims', 'text_chunks')
            """
        )
        present = {row[0] for row in cur.fetchall()}

    missing = {"papers", "experiments", "claims", "text_chunks"} - present
    if missing:
        raise RuntimeError(
            f"missing table(s) {sorted(missing)}; create the schema first "
            "with: psql -f init.sql"
        )

    if claim_type_check_allows_plan(conn) is False:
        raise RuntimeError(
            "claims.claim_type still rejects 'plan'.  Widen the constraint "
            "first:\n" + CLAIM_TYPE_MIGRATION_SQL
        )

    # The run has to be able to record what it failed to extract; without the
    # column the import would go through and quietly keep the old behaviour.
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM information_schema.columns"
            " WHERE table_schema = current_schema()"
            "   AND table_name = 'papers' AND column_name = 'extraction_report'"
        )
        if cur.fetchone() is None:
            raise RuntimeError(
                "papers.extraction_report is missing, so an incomplete import "
                "could not be told from a complete one.  Add it first:\n"
                + EXTRACTION_REPORT_MIGRATION_SQL
            )


def load_resume_state(
    conn: PgConnection, titles: Sequence[str], user_id: int = 1
) -> ResumeState:
    """Read back what the database already holds for a paper, by title.

    `titles` is tried as a whole: the title the model returns and the one in
    the content tree can differ, and either may be the one stored.  Every
    matching paper row is used, so a title that was imported more than once
    does not hide rows behind the first id.

    `evidence_path` is JSONB on claims and experiments but plain TEXT on
    text_chunks; `#>> '{}'` reads the JSON string back as the text it was
    written from.  Returns an empty state when the paper is not there yet,
    which is exactly the behaviour of a first run.

    The paper's own `extraction_report` is read too.  The rows say what got in;
    the report says what the last run failed to get in, and the gap between the
    two is the tables that are stored only in part -- invisible to any query
    over `experiments`, and readable only here.
    """
    wanted = [title for title in titles if title]
    if not wanted:
        return ResumeState([], set(), set())

    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM papers WHERE title = ANY(%s) AND user_id = %s ORDER BY id",
            (wanted, user_id),
        )
        paper_ids = [row[0] for row in cur.fetchall()]
        matched_title: str | None = None
        if not paper_ids:
            # The model re-cases and re-punctuates the title it reads, so the
            # spelling this run produced may not be the one on the row -- and
            # neither may be the content tree's.  Matching on the normalised
            # form is what keeps such a paper from being read as new: without
            # it the run would treat every unit as missing, extract the whole
            # paper again and insert a second paper row beside the first.
            for candidate in wanted:
                cur.execute(NORMALISED_TITLE_SQL, (candidate, user_id))
                found = cur.fetchall()
                if found:
                    paper_ids = [row[0] for row in found]
                    matched_title = found[0][1]
                    LOG.warning(
                        "Resume: %r matches the stored title %r once case and "
                        "punctuation are ignored; treating them as one paper",
                        candidate,
                        matched_title,
                    )
                    break
        if not paper_ids:
            LOG.info("Resume: no paper titled %r in the database yet", wanted[0])
            return ResumeState([], set(), set())

        cur.execute(
            "SELECT DISTINCT evidence_path #>> '{}' FROM claims "
            "WHERE paper_id = ANY(%s)",
            (paper_ids,),
        )
        text_paths = {row[0] for row in cur.fetchall() if row[0]}

        cur.execute(
            "SELECT DISTINCT evidence_path FROM text_chunks WHERE paper_id = ANY(%s)",
            (paper_ids,),
        )
        text_paths.update(row[0] for row in cur.fetchall() if row[0])

        cur.execute(
            "SELECT DISTINCT evidence_path #>> '{}' FROM experiments "
            "WHERE paper_id = ANY(%s)",
            (paper_ids,),
        )
        experiment_paths = {row[0] for row in cur.fetchall() if row[0]}

        # The last run's verdict, if there is one.  It is read for one reason
        # only: to find the tables that are half-stored, which no query over
        # the rows can distinguish from complete ones.
        cur.execute(
            "SELECT extraction_report FROM papers"
            " WHERE id = ANY(%s) AND extraction_report IS NOT NULL",
            (paper_ids,),
        )
        previous_lost: list[dict[str, Any]] = []
        previous_empty: list[str] = []
        for (report,) in cur.fetchall():
            if not isinstance(report, dict):
                continue
            lost = report.get("lost")
            if isinstance(lost, list):
                previous_lost.extend(entry for entry in lost if isinstance(entry, dict))
            read_empty = report.get("tables_read_empty")
            if isinstance(read_empty, list):
                previous_empty.extend(str(path) for path in read_empty if path)
        partial = sum(
            1 for entry in previous_lost if entry.get("reason") in PARTIAL_TABLE_REASONS
        )
        if partial:
            LOG.info(
                "Resume: the last run recorded %d table(s) stored incompletely;"
                " they are read again and their rows replaced",
                partial,
            )

    LOG.info(
        "Resume: paper id(s) %s already hold %d text evidence path(s) and "
        "%d experiment evidence path(s)",
        paper_ids,
        len(text_paths),
        len(experiment_paths),
    )
    return ResumeState(
        paper_ids, text_paths, experiment_paths, previous_lost, previous_empty, matched_title
    )


def store_paper(
    conn: PgConnection,
    paper_info: dict[str, Any],
    tree: dict[str, Any],
    replace: bool,
    status: str,
    reuse_existing: bool = False,
    match_title: str | None = None,
    user_id: int = 1,
) -> int:
    """Insert the paper and return its id.  Caller owns the transaction.

    With `reuse_existing` (--resume) an existing paper is kept and its id is
    returned: the run is topping it up, so its children must stay and the new
    rows must land under the same paper_id.  Without it an existing paper is
    an error, unless `replace` says to delete it first.

    `match_title` is the stored spelling the caller already resolved this paper
    to, when the model's spelling of it differs.  Using it for the lookup and
    for --replace's delete is what makes the run top up the row that exists
    instead of inserting a second one beside it.
    """
    with conn.cursor() as cur:
        title = match_title or paper_info["title"]
        cur.execute(
            "SELECT id FROM papers WHERE title = %s AND user_id = %s ORDER BY id",
            (title, user_id),
        )
        existing = [row[0] for row in cur.fetchall()]
        if not existing and match_title is None:
            # Same re-casing as in `load_resume_state`: the model's title for
            # this paper may not be the one on the row.  Without this, a plain
            # import would insert a near-duplicate paper and split its rows
            # across the two, and --replace would delete nothing and do the
            # same.
            cur.execute(NORMALISED_TITLE_SQL, (title, user_id))
            found = cur.fetchall()
            if found:
                existing = [row[0] for row in found]
                title = found[0][1]
                LOG.warning(
                    "Title %r matches %r once case and punctuation are ignored;"
                    " treating them as one paper",
                    paper_info["title"],
                    title,
                )

        if existing and not replace:
            if not reuse_existing:
                raise RuntimeError(
                    f"paper {paper_info['title']!r} already exists (id={existing}); "
                    "re-run with --replace to overwrite it or --resume to top it up"
                )
            LOG.info(
                "Resuming into existing paper id(s) %s; nothing is deleted",
                existing,
            )
            return existing[0]
        if existing:
            # ON DELETE CASCADE removes the old experiments, claims and chunks.
            # Deleted by the matched spelling: that is the row that exists.
            cur.execute(
                "DELETE FROM papers WHERE title = %s AND user_id = %s",
                (title, user_id),
            )
            LOG.info("Replaced existing paper id(s): %s", existing)

        cur.execute(
            PAPER_INSERT_SQL,
            (
                user_id,
                paper_info["title"],
                as_jsonb(paper_info.get("authors")),
                paper_info.get("abstract"),
                paper_info.get("domain"),
                as_jsonb(paper_info.get("method_tags")),
                as_jsonb(tree),
                status,
            ),
        )
        return cur.fetchone()[0]


def store_rows(
    conn: PgConnection,
    paper_id: int,
    experiments: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    dimension: int,
) -> tuple[int, int, int]:
    """Insert every child row for `paper_id`.  Caller owns the transaction."""
    experiment_rows = [
        (
            paper_id,
            row.get("exp_group_id"),
            row.get("task"),
            row.get("dataset"),
            row.get("model_name"),
            row.get("metric"),
            row.get("value"),
            as_jsonb(row.get("hyperparams")),
            row.get("is_ours"),
            as_jsonb(row.get("domain_specific")),
            as_jsonb(row.get("evidence_path")),
        )
        for row in experiments
    ]
    claim_rows = [
        (
            paper_id,
            row["claim_type"],
            row["content"],
            to_pgvector(row.get("embedding"), dimension),
            as_jsonb(row.get("domain_specific")),
            as_jsonb(row.get("evidence_path")),
        )
        for row in claims
    ]
    chunk_rows = [
        (
            paper_id,
            row.get("sec_title"),
            row["content"],
            to_pgvector(row.get("embedding"), dimension),
            row.get("evidence_path"),
            list(row.get("chunk_types") or []),
        )
        for row in chunks
    ]

    with conn.cursor() as cur:
        if experiment_rows:
            execute_values(cur, EXPERIMENT_INSERT_SQL, experiment_rows)
        if claim_rows:
            execute_values(cur, CLAIM_INSERT_SQL, claim_rows)
        if chunk_rows:
            # psycopg2's list adapter renders chunk_types as ARRAY[...] and the
            # column type pins the element type.
            execute_values(cur, CHUNK_INSERT_SQL, chunk_rows)

    return len(experiment_rows), len(claim_rows), len(chunk_rows)


def connect_db(dsn: str, args: argparse.Namespace) -> PgConnection:
    """Open a connection; libpq picks up PG* env vars for anything not passed."""
    if dsn:
        return psycopg2.connect(dsn)

    return psycopg2.connect(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        dbname=args.dbname,
    )


def validate_rows(
    paper_info: dict[str, Any] | None,
    tree: dict[str, Any],
    experiments: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    dimension: int,
) -> None:
    """Fail fast on shape problems before the transaction opens.

    Checks, in order: `paper_info` is an object with a non-empty title (a
    differing title on the tree is only warned about); `experiments[i].value`
    is numeric or None; `claims[i]` carries a non-empty `content`, a
    `claim_type` drawn from CLAIM_TYPES and a non-empty `evidence_path`;
    `text_chunks[i]` carries a non-empty `content`, a non-empty `evidence_path`
    and a non-empty `chunk_types` array; and every row's `embedding` is either
    None or a `dimension`-d vector.

    A malformed row must be caught here rather than halfway through an insert
    that would have to be rolled back.
    """
    if not isinstance(paper_info, dict) or not paper_info.get("title"):
        raise ValueError("paper_info must be an object with a non-empty 'title'")
    if not isinstance(tree, dict):
        raise ValueError("the content tree must be a JSON object")

    if tree.get("title") and tree["title"] != paper_info["title"]:
        LOG.warning(
            "content tree title %r does not match paper title %r",
            tree["title"],
            paper_info["title"],
        )

    for index, row in enumerate(experiments):
        if not isinstance(row, dict):
            raise ValueError(f"experiments[{index}] is not an object")
        if row.get("value") is not None and not isinstance(row["value"], (int, float)):
            raise ValueError(
                f"experiments[{index}].value is not numeric: {row['value']!r}"
            )

    for index, row in enumerate(claims):
        if not isinstance(row, dict):
            raise ValueError(f"claims[{index}] is not an object")
        if not row.get("content"):
            raise ValueError(f"claims[{index}].content is empty")
        if row.get("claim_type") not in CLAIM_TYPES:
            raise ValueError(
                f"claims[{index}].claim_type {row.get('claim_type')!r} "
                f"is not one of {sorted(CLAIM_TYPES)}"
            )
        if not row.get("evidence_path"):
            raise ValueError(f"claims[{index}].evidence_path is empty")
        _validate_vector(row.get("embedding"), dimension, f"claims[{index}]")

    for index, row in enumerate(chunks):
        if not isinstance(row, dict):
            raise ValueError(f"text_chunks[{index}] is not an object")
        if not row.get("content"):
            raise ValueError(f"text_chunks[{index}].content is empty")
        if not row.get("evidence_path"):
            raise ValueError(f"text_chunks[{index}].evidence_path is empty")
        chunk_types = row.get("chunk_types")
        if not isinstance(chunk_types, (list, tuple)) or not chunk_types:
            raise ValueError(
                f"text_chunks[{index}].chunk_types must be a non-empty array"
            )
        _validate_vector(row.get("embedding"), dimension, f"text_chunks[{index}]")


def _validate_vector(vector: Any, dimension: int, label: str) -> None:
    if vector is None:
        return
    if not isinstance(vector, (list, tuple)) or len(vector) != dimension:
        got = len(vector) if isinstance(vector, (list, tuple)) else type(vector).__name__
        raise ValueError(f"{label}.embedding is not {dimension}-d: {got}")


EXTRACTION_REPORT_MIGRATION_SQL = """
ALTER TABLE papers ADD COLUMN IF NOT EXISTS extraction_report JSONB;
""".strip()

REPORT_VERSION = 1


def effective_status(status: str, report: dict[str, Any] | None) -> str:
    """`partial` once any prepared unit failed to reach the database.

    A run can commit every row it managed to extract and still be incomplete:
    a table whose call failed, a text batch that never answered.  The rows that
    did land are worth keeping, so the import is not rolled back -- but the
    paper may not claim to be finished, or the gap is invisible to every reader
    downstream.
    """
    if report is not None and report.get("lost_total"):
        return "partial"
    return status


def build_extraction_report(
    *,
    mode: str,
    units_attempted: int,
    text_units: int,
    equations: int,
    stats: Stats,
    text_stats: TextStats,
    table_reports: Sequence[dict[str, Any]],
    notes_extra: dict[str, Any] | None = None,
    carried: Sequence[dict[str, Any]] = (),
    previous_lost: Sequence[dict[str, Any]] = (),
    count_attempt: bool = True,
) -> dict[str, Any]:
    """What this run prepared, what got in, and what did not make it.

    Written to `papers.extraction_report` so the gap survives the process: the
    log line that names a dropped table is gone the moment the console scrolls,
    and a paper missing a third of its blocks otherwise looks exactly like a
    finished one.

    Only problems are listed -- a paper with 200 clean blocks stores nothing
    per block.  `notes` keeps the counts that are not losses but do change how
    much the stored rows can be trusted.

    `carried` is the previous report's losses for units this run never looked
    at; they are still true, so they are kept (see `carry_forward_lost`).
    `previous_lost` is the whole previous list, read for one thing: how many
    times each unit has already been read, which is what puts a ceiling on
    retries.  `count_attempt` is False for an audit, which reads rows rather
    than running the stage and must not spend a unit's budget for a read it
    never made.
    """
    fresh = [*stats.lost, *text_stats.lost]
    stamp_attempts(fresh, previous_lost, counted=count_attempt)
    lost = merge_lost(fresh, carried)
    unverified = sum(
        1
        for report in table_reports
        if (report.get("row_check") or {}).get("reason") == "row count not recognised"
    )
    return {
        "version": REPORT_VERSION,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "units": {
            "tables": units_attempted,
            "text": text_units,
            "equations": equations,
        },
        "lost_total": len(lost),
        "lost": lost,
        # Not losses: tables the model read and reported nothing measurable in.
        # Kept so a later audit -- which has no model call to reach the same
        # verdict -- does not report them as gaps the run already dismissed.
        "tables_read_empty": sorted(stats.empty_paths),
        "notes": {
            "tables_empty": stats.empty_tables,
            "tables_empty_suspicious": stats.suspicious_empty,
            "tables_unverified": unverified,
            "tables_reread": stats.reread,
            "units_exhausted": stats.exhausted + text_stats.exhausted,
            "text_content_rewritten": text_stats.content_mismatches,
            "rows_dropped": stats.dropped,
            "rows_deduped": stats.deduped,
            "carried_from_previous_run": len(lost) - len(fresh),
            **(notes_extra or {}),
        },
        "repair": (
            "the missing units are the ones absent from the data tables: re-run "
            "this tree with --resume to retry exactly them"
        ),
    }


def stamp_attempts(
    fresh: Sequence[dict[str, Any]],
    previous_lost: Sequence[dict[str, Any]],
    *,
    counted: bool,
) -> None:
    """Record how many times each unit has now been prepared, in place.

    The count is what stops a unit the model cannot answer from being re-read
    forever: `ResumeState.exhausted_paths` reads it back and skips anything at
    the ceiling.  Only a run that asked the model spends a read -- an audit
    reads rows, and its entries start at zero so the repairs they trigger get
    the full budget.  A unit with no prior entry and a real read is on its
    first; one the previous report named is on its next.
    """
    prior = {
        (entry.get("kind"), str(entry.get("evidence_path"))): int(entry.get("attempts") or 0)
        for entry in previous_lost
    }
    for entry in fresh:
        key = (entry.get("kind"), str(entry.get("evidence_path")))
        seen = prior.get(key, 0)
        entry["attempts"] = seen + 1 if counted else seen


def merge_lost(
    fresh: Sequence[dict[str, Any]], carried: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """This run's losses plus the inherited ones, one entry per unit.

    A run can only speak for the units it looked at; everything else in the old
    report is still the paper's state.  Where both name the same unit the fresh
    verdict wins, because it was reached by reading the unit rather than by
    inheriting a note about it.
    """
    seen = {
        (entry.get("kind"), str(entry.get("evidence_path"))) for entry in fresh
    }
    return [
        *fresh,
        *(
            entry
            for entry in carried
            if (entry.get("kind"), str(entry.get("evidence_path"))) not in seen
        ),
    ]


def carry_forward_lost(
    previous_lost: Sequence[dict[str, Any]], attempted: set[tuple[str, str]]
) -> list[dict[str, Any]]:
    """The old report's losses for units this run never looked at.

    A run re-reads the units the database is missing, plus the tables the last
    report called incomplete -- nothing else.  For everything else the old
    entry is still the best knowledge there is, and dropping it would let a
    paper that is missing rows report itself as complete: exactly the failure
    the report exists to prevent.
    """
    return [
        entry
        for entry in previous_lost
        if (entry.get("kind"), str(entry.get("evidence_path"))) not in attempted
    ]


def attempted_units(
    table_reports: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    text_stats: TextStats | None,
) -> set[tuple[str, str]]:
    """The units this run looked at, keyed the way the report lists them.

    Tables come from the per-table reports, which include the ones whose call
    failed.  Text and equations come from what the stage prepared: the rows it
    produced plus the blocks it recorded as lost.
    """
    attempted = {
        ("table", str(report["evidence_path"]))
        for report in table_reports
        if report.get("evidence_path")
    }
    if text_stats is not None:
        attempted |= {("text", str(row["evidence_path"])) for row in chunks}
        attempted |= {
            ("text", str(entry["evidence_path"])) for entry in text_stats.lost
        }
    return attempted


def store_extraction_report(
    conn: PgConnection, paper_id: int, status: str, report: dict[str, Any]
) -> None:
    """Record the run's verdict on the paper row.  Caller owns the transaction.

    The paper's status and its report are written in the same transaction as
    the rows they describe, so a paper can never be committed as `done` with a
    report that says otherwise.  This is the only UPDATE in the pipeline: every
    other write path inserts, and a resume run reaches this one without
    inserting a paper row.
    """
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE papers SET status = %s, extraction_report = %s,"
            " updated_at = NOW() WHERE id = %s",
            (status, as_jsonb(report), paper_id),
        )
        if cur.rowcount != 1:
            raise RuntimeError(
                f"extraction report for paper_id={paper_id} touched "
                f"{cur.rowcount} row(s); the paper row is gone"
            )


def log_extraction_report(report: dict[str, Any]) -> None:
    """Print the verdict the paper row now carries.

    The same information is in `papers.extraction_report`, but a log line is
    what someone watching the run sees, and the run is the only moment when
    re-running it is the obvious next step.
    """
    lost = report.get("lost") or []
    if not lost:
        LOG.info("Extraction complete: nothing prepared was dropped")
        return
    LOG.warning(
        "INCOMPLETE: %d unit(s) were prepared and did not make it into the "
        "database.  The paper is marked 'partial' and the list is in "
        "papers.extraction_report:",
        len(lost),
    )
    for entry in lost:
        detail = f" -- {entry['detail']}" if entry.get("detail") else ""
        LOG.warning(
            "  %-5s %-12s %s%s",
            entry["kind"],
            entry["reason"],
            entry["evidence_path"],
            detail,
        )
    LOG.warning(
        "Re-run this content tree with --resume to retry exactly these units: "
        "it re-attempts whatever the data tables do not hold and leaves the "
        "stored rows alone."
    )


# Titles come from the model, which re-cases and re-punctuates what it read, so
# the same paper can come back spelled two ways.  This is the comparison that
# treats those as one paper; it matches the normalisation in `main.py` and in
# `check_completeness.py`, and the CJK range keeps Chinese titles intact.
NORMALISED_TITLE_SQL = (
    "SELECT id, title FROM papers"
    " WHERE regexp_replace(lower(title), '[^0-9a-z一-鿿]+', '', 'g')"
    "     = regexp_replace(lower(%s), '[^0-9a-z一-鿿]+', '', 'g')"
    "   AND user_id = %s"
    " ORDER BY id"
)


def find_papers_by_title(
    conn: PgConnection, title: str, user_id: int = 1
) -> list[int]:
    """Paper ids for this title, falling back to a case/punctuation-blind match.

    The stored title is the model's version of what it read, so it can differ
    from the content tree's in case, spacing and punctuation: the tree says
    "CONTRASTIVE LEARNING WITH HARD NEGATIVE SAMPLES" and `papers` holds
    "Contrastive Learning with Hard Negative Samples".  An audit has no model
    call to ask for the other spelling, and an exact-match-only lookup fails on
    exactly the papers an audit is for.

    An exact match wins outright; the normalised comparison is only consulted
    when nothing matches exactly, and the caller decides what to do with the
    list it gets back.
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM papers WHERE title = %s AND user_id = %s ORDER BY id",
            (title, user_id),
        )
        exact = [row[0] for row in cur.fetchall()]
        if exact:
            return exact
        cur.execute(NORMALISED_TITLE_SQL, (title, user_id))
        return [row[0] for row in cur.fetchall()]


def audit_extraction(
    conn: PgConnection, tree: dict[str, Any], args: argparse.Namespace
) -> int:
    """Record what the database is missing for an already-imported paper.

    For a paper imported before the report existed, the stored rows are the
    only evidence of what got in, and they cannot say whether an absent unit
    was lost or never had anything to store.  This rebuilds the unit list the
    import would have prepared, subtracts what the data tables already hold,
    and writes the difference as the paper's report -- so an old paper ends up
    with the status a fresh import would have given it, at no API cost.

    Prose blocks and equations always produce a row, so any that are absent
    were lost, whatever the reason.  A table is different: no rows is also the
    right outcome for a sample dump or a theory table, so each absent table
    goes through `check_table_rows` -- the same test a live run applies -- and
    only one that warns is counted.  A table whose rows cannot be counted is
    neither: it goes under `tables_unknown`, because guessing would be worse
    than saying "not known".
    """
    title = tree.get("title") or ""
    ids = find_papers_by_title(conn, title, args.user_id)
    if not ids:
        LOG.error(
            "No paper row matches %r, so there is nothing to audit; import it "
            "first (--write-db)",
            title,
        )
        return 1
    if len(ids) > 1:
        LOG.warning(
            "%d papers share this title (ids %s); the report is written to the "
            "first, and the rows of all of them count as present",
            len(ids),
            ids,
        )
    # Resolved to the stored spelling before the state is loaded, because that
    # is the key the row was written under.
    with conn.cursor() as cur:
        cur.execute("SELECT title FROM papers WHERE id = %s", (ids[0],))
        stored = cur.fetchone()
    resume = load_resume_state(
        conn, [stored[0] if stored else title], args.user_id
    )
    if resume.paper_id is None:
        LOG.error("papers.id=%s disappeared while auditing", ids[0])
        return 1

    text_stats = TextStats()
    table_units = build_table_units(tree)
    text_blocks = build_text_blocks(
        tree, args.min_chars, args.include_preamble, text_stats
    )
    equations = build_equation_blocks(tree, args.include_preamble, text_stats)

    lost: list[dict[str, Any]] = []
    for block in [*text_blocks, *equations]:
        if block.evidence_path not in resume.text_paths:
            lost.append(
                unit_loss(
                    "text",
                    block.evidence_path,
                    "not_in_db",
                    "no claim or text_chunk row for this block",
                )
            )

    empty_tables = 0
    unknown_tables = 0
    read_empty = set(resume.previous_empty)
    for unit in table_units:
        if unit.evidence_path in resume.experiment_paths:
            continue
        if unit.evidence_path in read_empty:
            # A run that reached the model already asked about this table and
            # was told there is nothing measurable in it.  Counting rows can
            # only disagree with that verdict, never correct it.
            empty_tables += 1
            continue
        check = check_table_rows(unit, 0)
        if check["warned"]:
            lost.append(
                unit_loss(
                    "table",
                    unit.evidence_path,
                    "not_in_db",
                    f"the table prints {check['table_data_rows']} data row(s), "
                    "none stored",
                )
            )
        elif check.get("reason"):
            empty_tables += 1
        else:
            unknown_tables += 1

    stats = Stats(empty_tables=empty_tables, lost=lost)
    # The audit judges a unit from the rows it finds: absent means lost.  Which
    # has one blind spot -- a unit that *has* rows cannot be judged at all, so
    # a table the last run stored only in part passes for complete here.  Those
    # entries are inherited from the old report instead of being dropped in
    # silence, which is what would otherwise happen to the only record of them.
    carried = [
        entry
        for entry in resume.previous_lost
        if str(entry.get("evidence_path"))
        in (resume.text_paths | resume.experiment_paths)
    ]
    report = build_extraction_report(
        mode="audit",
        units_attempted=len(table_units),
        text_units=len(text_blocks),
        equations=len(equations),
        stats=stats,
        text_stats=text_stats,
        table_reports=[],
        notes_extra={"audited": True, "tables_unknown": unknown_tables},
        carried=carried,
        previous_lost=resume.previous_lost,
        count_attempt=False,
    )
    # An audit reads rows, it does not run the stages, so these have no value
    # to report -- null says unknown, where 0 would claim they were measured.
    for key in ("rows_dropped", "rows_deduped", "text_content_rewritten"):
        report["notes"][key] = None

    paper_id = resume.paper_id
    status = effective_status(args.status, report)
    store_extraction_report(conn, paper_id, status, report)
    conn.commit()
    LOG.info(
        "Audit of paper_id=%d: %d unit(s) missing from the database, status=%s "
        "(%d table(s) empty by nature, %d table(s) unverifiable, "
        "%d inherited from the previous report)",
        paper_id,
        report["lost_total"],
        status,
        empty_tables,
        unknown_tables,
        len(carried),
    )
    log_extraction_report(report)
    return 0


def run_audit(tree: dict[str, Any], args: argparse.Namespace) -> int:
    """`--audit-db` on its own path, not a flag on the import.

    An audit needs a database and nothing else: no API key, no dashscope, no
    model.  Routing it through `run_pipeline` would make it depend on all
    three, for a run that never calls anything.
    """
    if psycopg2 is None:
        LOG.error("The 'psycopg2' package is required for --audit-db")
        return 2
    conn = None
    try:
        conn = connect_db(args.dsn, args)
        preflight_schema(conn)
        return audit_extraction(conn, tree, args)
    except Exception as exc:
        LOG.error("Cannot audit: %s", exc)
        return 1
    finally:
        if conn is not None:
            conn.close()


def write_to_db(
    conn: PgConnection,
    paper_info: dict[str, Any],
    tree: dict[str, Any],
    experiments: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    replace: bool,
    status: str,
    dimension: int,
    resume: ResumeState | None = None,
    report: dict[str, Any] | None = None,
    user_id: int = 1,
) -> tuple[int, int, int, int]:
    """Insert the paper and all of its rows in one transaction.

    Returns (paper_id, n_experiments, n_claims, n_chunks).  Any failure rolls
    the whole import back, so a paper is never left with partial children.

    With `resume` nothing is deleted: an existing paper row is reused and the
    rows handed in are appended to it.  The caller has already dropped the
    work items the database covers, so those rows are the missing ones.

    `report` is the run's own verdict on what it could not extract; it is
    written alongside the rows so the paper's status cannot disagree with them.
    """
    paper_info = strip_nul(paper_info)
    tree = strip_nul(tree)
    experiments = [strip_nul(row) for row in experiments]
    claims = [strip_nul(row) for row in claims]
    chunks = [strip_nul(row) for row in chunks]
    if report is not None:
        report = strip_nul(report)
    validate_rows(paper_info, tree, experiments, claims, chunks, dimension)
    try:
        paper_id = store_paper(
            conn,
            paper_info,
            tree,
            replace,
            status,
            reuse_existing=resume is not None,
            match_title=resume.matched_title if resume is not None else None,
            user_id=user_id,
        )
        if resume is not None:
            replace_partial_rows(conn, paper_id, resume.partial_paths, experiments)
        n_experiments, n_claims, n_chunks = store_rows(
            conn, paper_id, experiments, claims, chunks, dimension
        )
        if report is not None:
            store_extraction_report(
                conn, paper_id, effective_status(status, report), report
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return paper_id, n_experiments, n_claims, n_chunks


def replace_partial_rows(
    conn: PgConnection,
    paper_id: int,
    partial_paths: set[str],
    experiments: Sequence[dict[str, Any]],
) -> int:
    """Drop the stale rows of a table that is being read again.

    A table the last report called incomplete carries rows that are known to be
    missing some of their siblings.  This run reads the table again, and its
    records hold the same evidence path as the old ones, so inserting them
    beside those would leave the table looking twice as complete while still
    being wrong.  The old rows go first, in the same transaction as the new
    ones, so the two can never both be visible.

    Only tables the new read actually produced records for are touched: a read
    that came back empty leaves what is stored alone, because dropping the
    partial rows as well would be worse than keeping them.
    Returns how many rows were removed.
    """
    fresh = {row["evidence_path"] for row in experiments}
    replace = sorted(fresh & partial_paths)
    if not replace:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM experiments WHERE paper_id = %s"
            " AND evidence_path #>> '{}' = ANY(%s)",
            (paper_id, replace),
        )
        removed = cur.rowcount
    LOG.info(
        "Re-read %d incomplete table(s); replaced %d stored row(s)",
        len(replace),
        removed,
    )
    return removed


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def strip_nul(value: Any) -> Any:
    """Remove NUL characters from a nested structure.

    MinerU occasionally emits ``\\x00`` (here, before an email address) and
    PostgreSQL's JSONB cannot store it: the whole import would roll back at the
    paper insert.  The tree and every row go through this before the write.
    """
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [strip_nul(item) for item in value]
    if isinstance(value, dict):
        return {strip_nul(key): strip_nul(item) for key, item in value.items()}
    return value


# --------------------------------------------------------------------------- #
# Incremental journal
# --------------------------------------------------------------------------- #

JOURNAL_NAME = "journal.jsonl"


@dataclass
class JournalState:
    """What an existing journal already holds, keyed for resume and import."""

    paper_info: dict[str, Any] | None = None
    tables: dict[str, dict[str, Any]] = field(default_factory=dict)
    texts: dict[str, dict[str, Any]] = field(default_factory=dict)
    report: dict[str, Any] | None = None

    def text_rows(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        claims: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = []
        for record in self.texts.values():
            claims.extend(record.get("claims") or [])
            chunk = record.get("chunk")
            if isinstance(chunk, dict):
                chunks.append(chunk)
        return claims, chunks


class Journal:
    """Append-only JSONL log of every prepared unit.

    A run keeps its rows in memory until the final transaction, so a process
    that dies mid-way leaves nothing behind.  This log is written after every
    table and every text batch, flushed and fsynced, and can be replayed by
    `--import-journal` or skipped by `--resume`.
    """

    def __init__(self, path: Path, resume: bool = False) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a" if resume else "w", encoding="utf-8")

    def _append(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def paper(self, paper_info: dict[str, Any]) -> None:
        self._append({"kind": "paper", "paper_info": paper_info})

    def table(
        self,
        evidence_path: str,
        rows: Sequence[dict[str, Any]],
        report: dict[str, Any],
        empty: bool,
    ) -> None:
        self._append(
            {
                "kind": "table",
                "evidence_path": evidence_path,
                "rows": list(rows),
                "report": report,
                "empty": empty,
            }
        )

    def text(
        self,
        evidence_path: str,
        claims: Sequence[dict[str, Any]],
        chunk: dict[str, Any] | None,
    ) -> None:
        self._append(
            {
                "kind": "text",
                "evidence_path": evidence_path,
                "claims": list(claims),
                "chunk": chunk,
            }
        )

    def report(self, report: dict[str, Any]) -> None:
        self._append({"kind": "report", "report": report})

    def close(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass


def load_journal(path: Path) -> JournalState | None:
    """Read a journal, ignoring a torn last line from a killed process."""
    if not path.is_file():
        return None
    state = JournalState()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            kind = record.get("kind")
            if kind == "paper":
                paper = record.get("paper_info")
                if isinstance(paper, dict):
                    state.paper_info = paper
            elif kind == "table":
                path_key = str(record.get("evidence_path") or "")
                if path_key:
                    state.tables[path_key] = record
            elif kind == "text":
                path_key = str(record.get("evidence_path") or "")
                if path_key:
                    state.texts[path_key] = record
            elif kind == "report":
                report = record.get("report")
                if isinstance(report, dict):
                    state.report = report
    return state


def journal_resume_state(state: JournalState | None) -> ResumeState | None:
    """A ResumeState that says every journaled unit is already done."""
    if state is None:
        return None
    return ResumeState(
        paper_ids=[],
        text_paths=set(state.texts),
        experiment_paths=set(state.tables),
        previous_lost=[],
        previous_empty=[
            path for path, record in state.tables.items() if record.get("empty")
        ],
        matched_title=None,
    )


def merge_resume_states(
    db_state: ResumeState | None, journal_state: ResumeState | None
) -> ResumeState | None:
    """Union the database's completed paths with the journal's."""
    if db_state is None:
        return journal_state
    if journal_state is None:
        return db_state
    return ResumeState(
        paper_ids=db_state.paper_ids,
        text_paths=db_state.text_paths | journal_state.text_paths,
        experiment_paths=db_state.experiment_paths | journal_state.experiment_paths,
        previous_lost=db_state.previous_lost,
        previous_empty=db_state.previous_empty + journal_state.previous_empty,
        matched_title=db_state.matched_title,
    )


def dedupe_experiments(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = experiment_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def dedupe_claims(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        key = claim_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def dedupe_chunks(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        path = str(row.get("evidence_path") or "")
        if path in seen:
            continue
        seen.add(path)
        out.append(row)
    return out


def abbreviate_vectors(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy rows for printing, replacing each vector with a short summary."""
    preview: list[dict[str, Any]] = []
    for row in rows:
        copy = dict(row)
        vector = copy.get("embedding")
        if isinstance(vector, (list, tuple)):
            head = ", ".join(f"{value:.4f}" for value in list(vector)[:3])
            copy["embedding"] = f"<{len(vector)}-d vector: {head}, ...>"
        preview.append(copy)
    return preview


def print_prepared(
    paper_info: dict[str, Any] | None,
    experiments: Sequence[dict[str, Any]],
    claims: Sequence[dict[str, Any]],
    chunks: Sequence[dict[str, Any]],
    limit: int,
    write_db: bool = False,
    row_warnings: Sequence[dict[str, Any]] = (),
) -> None:
    """Print what is ready to insert."""
    print()
    print("=" * 78)
    print(
        "PREPARED FOR INSERT"
        if write_db
        else "PREPARED FOR INSERT -- no database connection was opened"
    )
    print("=" * 78)

    def show(name: str, rows: Sequence[dict[str, Any]]) -> None:
        shown = rows if limit <= 0 else rows[:limit]
        print(f"\n--- {name}: {len(rows)} row(s) ---")
        if not rows:
            print("[]")
            return
        print(json.dumps(abbreviate_vectors(shown), ensure_ascii=False, indent=2))
        if len(shown) < len(rows):
            print(f"... {len(rows) - len(shown)} more row(s) not shown")

    if paper_info is not None:
        print("\n--- papers: 1 row ---")
        print(json.dumps(paper_info, ensure_ascii=False, indent=2))
    show("experiments", experiments)
    show("claims", claims)
    show("text_chunks", chunks)

    print()
    print("=" * 78)
    print(
        f"Totals: 1 paper, {len(experiments)} experiment(s), "
        f"{len(claims)} claim(s), {len(chunks)} text chunk(s)"
    )
    if row_warnings:
        lost = sum(w.get("lost_rows") or 0 for w in row_warnings)
        print()
        print("!" * 78)
        print(
            f"!! 警告：{len(row_warnings)} 张表格疑似丢失行，合计约 {lost} 行未入库"
        )
        print("!! 以下是怀疑模型合并了同名行的表格，请核对后再入库：")
        for warning in row_warnings:
            print(
                f"!!   {warning.get('evidence_path')}: "
                f"原表 {warning.get('table_data_rows')} 行 -> "
                f"模型返回 {warning.get('model_records')} 行 "
                f"(少 {warning.get('lost_rows')} 行)"
            )
        print("!" * 78)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Batch scan mode
# --------------------------------------------------------------------------- #

# What a scan looks for under each subdirectory, and the layout it expects:
# parsed/<paper>/content_tree.json, as build_content_tree.py and parse_pdf.py
# leave it.
SCAN_TREE_NAME = "content_tree.json"
# Printed instead of raising when a scan finds nothing to do.  The front end
# polls stdout, so this is the signal that the directory held no new paper.
NO_NEW_PAPERS_MESSAGE = "未找到需要处理的新论文"


def find_content_trees(root: Path) -> list[Path]:
    """Every content_tree.json one level under `root`, in directory-name order.

    One level only, which is the layout the parsers produce; a nested copy is
    never picked up by accident.  A missing, unreadable or empty directory is
    not an error: it simply yields no tree, and the caller reports that as
    "nothing to do" rather than as a failure.
    """
    if not root.is_dir():
        return []
    try:
        children = sorted(child for child in root.iterdir() if child.is_dir())
    except OSError as exc:
        LOG.error("Cannot list %s: %s", root, exc)
        return []
    return [
        child / SCAN_TREE_NAME
        for child in children
        if (child / SCAN_TREE_NAME).is_file()
    ]


def load_known_titles(
    conn: PgConnection, titles: Sequence[str], user_id: int = 1
) -> set[str]:
    """The subset of `titles` the papers table already accounts for.

    Both keys are checked, because they can differ: `papers.title` holds what
    the model read out of the paper, and `papers.content_tree ->> 'title'` holds
    the title the content tree itself carried.  A paper imported from this very
    tree is therefore found even when the model named it differently, and a
    title the model normalised on the way in does not make the scan import the
    same paper twice.
    """
    wanted = [title for title in titles if title]
    if not wanted:
        return set()

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT title FROM papers
            WHERE title = ANY(%s) AND user_id = %s
            UNION
            SELECT content_tree ->> 'title' FROM papers
            WHERE content_tree ->> 'title' = ANY(%s) AND user_id = %s
            """,
            (wanted, user_id, wanted, user_id),
        )
        return {row[0] for row in cur.fetchall() if row[0]}


def run_scan(args: argparse.Namespace) -> int:
    """Run the pipeline over every content tree under --scan-dir.

    Dedup before extraction: the titles are read out of the trees and checked
    against the `papers` table in one query, so a paper that was already
    imported is skipped without spending a single API call.  Each remaining
    tree then goes through `run_pipeline`, which opens its own connection and
    owns its own transaction, so the trees are isolated from one another: one
    that fails is logged and counted while the rest still run.  Nothing here
    raises for an empty directory -- that is the ordinary "no new papers" case
    and exits 0, which is what a scheduled job needs.
    """
    trees = find_content_trees(args.scan_dir)
    if not trees:
        print(NO_NEW_PAPERS_MESSAGE)
        LOG.info(
            "Scan: no %s under %s; nothing to do", SCAN_TREE_NAME, args.scan_dir
        )
        return 0

    LOG.info("Scan: %d content tree(s) under %s", len(trees), args.scan_dir)

    failures = 0
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for path in trees:
        try:
            loaded.append((path, load_content_tree(path)))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            LOG.error("Cannot read %s: %s", path, exc)
            failures += 1

    # A dry run makes no API call and writes nothing, so it needs neither the
    # database nor the dedup check: every tree is previewed as it comes.
    known: set[str] = set()
    if not args.dry_run:
        if psycopg2 is None:
            LOG.error(
                "The 'psycopg2' package is required for --scan: "
                "pip install psycopg2-binary"
            )
            return 2
        try:
            conn = connect_db(args.dsn, args)
            try:
                preflight_schema(conn)
                known = load_known_titles(
                    conn,
                    [tree.get("title") for _, tree in loaded],
                    args.user_id,
                )
            finally:
                conn.close()
        except Exception as exc:
            LOG.error("Cannot use the database: %s", exc)
            return 1
        LOG.info(
            "Scan: %d of %d title(s) already in the database",
            len(known),
            len(loaded),
        )

    processed = skipped = 0
    for path, tree in loaded:
        title = as_str(tree.get("title"))
        if title and title in known:
            print(f"SKIP: 论文已存在 ({title})")
            LOG.info("SKIP: %s is already in the database", path)
            skipped += 1
            continue
        if not title:
            LOG.warning(
                "%s carries no title, so it cannot be checked against the "
                "database and is extracted again",
                path,
            )

        LOG.info("=== %s ===", path)
        # --out-dir names one directory, and every paper would write its
        # paper_info.json into it; in a scan each paper gets its own
        # subdirectory, named after the parsed/<paper> folder it came from, so
        # the papers do not overwrite one another.
        paper_args = argparse.Namespace(**vars(args))
        paper_args.journal_stem = path.parent.name
        if args.out_dir is not None:
            paper_args.out_dir = args.out_dir / path.parent.name

        try:
            code = run_pipeline(tree, paper_args)
        except Exception as exc:  # one bad tree must not end the batch
            LOG.error("Failed on %s: %s", path, exc)
            code = 1
        if code:
            failures += 1
            LOG.error("Failed: %s (exit code %d)", path, code)
        else:
            processed += 1

    LOG.info(
        "Scan done: %d processed, %d skipped as already present, %d failed",
        processed,
        skipped,
        failures,
    )
    if not processed and not failures:
        print(NO_NEW_PAPERS_MESSAGE)
    return 1 if failures else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-shot extraction: paper metadata, experiments, text chunks and "
            "claims.  Rows are assembled in memory and printed; --write-db "
            "additionally inserts them into PostgreSQL in one transaction."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="path to content_tree.json; omit it with --scan, which walks "
             "--scan-dir instead",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="batch mode: process every content_tree.json under --scan-dir, "
             "skipping the papers the database already holds (the paper is "
             "identified by the title in its content tree)",
    )
    parser.add_argument(
        "--scan-dir",
        type=Path,
        default=Path(__file__).with_name("parsed"),
        help="directory --scan walks, one level deep, for "
             "<paper>/content_tree.json (default: the parsed/ directory beside "
             "this script)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="optional directory for the prepared JSON files (default: none; "
             "the result is only printed)",
    )
    parser.add_argument(
        "--journal-dir",
        type=Path,
        default=None,
        help="directory for the incremental journal; every prepared table and "
             "text batch is appended to <dir>/journal.jsonl (default: "
             "runs/<paper>/ beside this script)",
    )
    parser.add_argument(
        "--no-journal",
        action="store_true",
        help="do not write the incremental journal",
    )
    parser.add_argument(
        "--import-journal",
        type=Path,
        default=None,
        help="skip extraction and import the rows already in this journal file "
             "(the content tree is still required; implies --write-db)",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("paper", "experiments", "text"),
        default=("paper", "experiments", "text"),
        help="stages to run (default: all three; the text stage includes "
             "claim extraction and embedding)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible endpoint used by the SDK for the chat model "
             f"(default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--api-key",
        default=None,
        help="chat API key; defaults to $LLM_API_KEY, then $DASHSCOPE_API_KEY, "
             "then $OPENAI_API_KEY",
    )
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="disable hybrid-model reasoning; faster and avoids long-table timeouts",
    )
    thinking.add_argument(
        "--thinking",
        dest="enable_thinking",
        action="store_true",
        help="force hybrid-model reasoning on",
    )
    thinking.set_defaults(enable_thinking=None)
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"per-request timeout in seconds, applied to every chat call "
             f"(default: {DEFAULT_TIMEOUT:.0f})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"retries after a failed chat call, so "
             f"{DEFAULT_MAX_RETRIES + 1} attempts in total "
             f"(default: {DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help="maximum characters of a table sent to the model",
    )
    parser.add_argument(
        "--text-max-chars",
        type=int,
        default=DEFAULT_TEXT_MAX_CHARS,
        help=f"maximum characters of one text block in the unified prompt "
             f"(default: {DEFAULT_TEXT_MAX_CHARS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_TEXT_BATCH_SIZE,
        help=f"text blocks per unified LLM call, 5-10 recommended "
             f"(default: {DEFAULT_TEXT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(
            os.getenv(
                "EXTRACT_CALL_CONCURRENCY", str(DEFAULT_CALL_CONCURRENCY)
            )
        ),
        help=f"LLM calls to run at once within one paper, "
             f"1-{MAX_CALL_CONCURRENCY} (default: {DEFAULT_CALL_CONCURRENCY}). "
             f"The global LLM_REQUESTS_PER_MINUTE budget still applies to "
             f"every call; this only overlaps the waiting",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="directory for cached completions, keyed by model + full prompt "
             "(default: $LLM_CACHE_DIR or runs/llm_cache). Skipped by "
             "--replace, whose purpose is to ask the model again",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="do not read or write the LLM response cache for this run",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=DEFAULT_MIN_TEXT_CHARS,
        help=f"skip text blocks shorter than this many characters "
             f"(default: {DEFAULT_MIN_TEXT_CHARS})",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=Path(__file__).with_name(VOCAB_FILE_NAME),
        help=f"chunk_types vocabulary file: the labels the model may reuse, "
             f"plus the synonym table that folds near-misses onto them.  It is "
             f"created from the standard labels when absent and grows as new "
             f"labels are coined (default: {VOCAB_FILE_NAME} beside this script)",
    )
    parser.add_argument(
        "--include-preamble",
        action="store_true",
        help="also label the Preamble section (title, authors, affiliations, "
             "licence); skipped by default as front-matter noise",
    )
    parser.add_argument(
        "--llm-sleep",
        type=float,
        default=DEFAULT_LLM_SLEEP,
        help=f"seconds to sleep after each unified batch call "
             f"(default: {DEFAULT_LLM_SLEEP})",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        help=f"DashScope embedding model (default: {DEFAULT_EMBEDDING_MODEL})",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=DEFAULT_DIMENSION,
        help=f"expected vector dimension (default: {DEFAULT_DIMENSION})",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=DEFAULT_EMBED_BATCH_SIZE,
        help=f"texts per embedding call, 1-{DEFAULT_EMBED_BATCH_SIZE} "
             f"(default: {DEFAULT_EMBED_BATCH_SIZE})",
    )
    parser.add_argument(
        "--embed-max-chars",
        type=int,
        default=DEFAULT_EMBED_MAX_CHARS,
        help=f"truncate text to this many chars before embedding "
             f"(default: {DEFAULT_EMBED_MAX_CHARS})",
    )
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="skip the embedding stage (rows are prepared without vectors)",
    )
    parser.add_argument(
        "--write-db",
        action="store_true",
        help="insert the paper, its experiments, claims and text chunks into "
             "PostgreSQL in one transaction (default: print only, no writes)",
    )
    parser.add_argument(
        "--dsn",
        default=os.getenv("DATABASE_URL", DEFAULT_DSN),
        help=f"PostgreSQL connection string; wins over the --host/--port/... "
             f"options (default: $DATABASE_URL or {DEFAULT_DSN})",
    )
    parser.add_argument("--host", default=os.getenv("PGHOST", "localhost"),
                        help="database host, used only when --dsn is empty")
    parser.add_argument("--port", type=int, default=int(os.getenv("PGPORT", "5432")),
                        help="database port, used only when --dsn is empty")
    parser.add_argument("--user", default=os.getenv("PGUSER", "qgent"),
                        help="database user, used only when --dsn is empty")
    parser.add_argument("--password", default=os.getenv("PGPASSWORD"),
                        help="database password, used only when --dsn is empty")
    parser.add_argument("--dbname", default=os.getenv("PGDATABASE", "qgent_db"),
                        help="database name, used only when --dsn is empty")
    parser.add_argument(
        "--user-id",
        type=int,
        default=1,
        help="papers.user_id owner for this import (default: 1, the "
             "bootstrap owner); the web worker passes the task's user",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="with --write-db: delete an existing paper with the same title "
             "(cascades to its experiments, claims and chunks) before importing",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="top up an existing paper instead of redoing it: skip every table "
             "and text block the database or the incremental journal already "
             "holds, keep the paper row and insert only the missing rows.  "
             "Tables the last report called incomplete are read again and their "
             "rows replaced, so a paper that stored half a table can be "
             "repaired (needs the database; --replace wins)",
    )
    parser.add_argument(
        "--status",
        default="done",
        help="papers.status value for the imported paper (default: done)",
    )
    parser.add_argument(
        "--audit-db",
        action="store_true",
        help="for a paper that is already imported: rebuild the unit list, "
             "subtract what the data tables hold, and record the difference in "
             "papers.extraction_report (status becomes partial when there is "
             "any).  Makes no model call and needs no API key -- the zero-cost "
             "counterpart of an import, for rows stored before the report "
             "existed.  Pass the same --min-chars/--include-preamble the "
             "import used, or the unit list differs from the one it prepared",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="keep exact duplicate experiment rows found in multiple tables",
    )
    parser.add_argument(
        "--print-rows",
        type=int,
        default=DEFAULT_PRINT_ROWS,
        help=f"rows shown per table in the preview, 0 for all "
             f"(default: {DEFAULT_PRINT_ROWS})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only report what would be sent to the model; make no API calls",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def dry_run(tree: dict[str, Any], args: argparse.Namespace) -> None:
    front_matter = front_matter_text(tree)
    abstract = section_text(tree, re.compile(r"\babstract\b", re.IGNORECASE))
    tables = build_table_units(tree)
    stats = TextStats()
    blocks = build_text_blocks(tree, args.min_chars, args.include_preamble, stats)
    batches = chunk_text_blocks(blocks, args.batch_size)

    print(f"Title: {tree.get('title')!r}")
    print(f"Front matter: {len(front_matter)} chars")
    print(f"Abstract: {len(abstract)} chars")
    print()
    print(f"Experiment tables: {len(tables)} (one API call each; prose is excluded)")
    for unit in tables:
        preview = " ".join(unit.table.split())[:100]
        print(
            f"  {unit.sec_title!r} block {unit.block_index}: "
            f"{len(unit.table)} chars, caption_candidates={len(unit.captions)}"
        )
        print(f"      {preview}...")
    print()
    print(
        f"Text blocks: {len(blocks)} in {len(batches)} batch(es) of up to "
        f"{args.batch_size} (one API call each; labels and claims together)"
    )
    print(
        f"  skipped: {stats.skipped_preamble} preamble, "
        f"{stats.skipped_boilerplate} boilerplate, "
        f"{stats.skipped_caption} caption, "
        f"{stats.skipped_short} shorter than {args.min_chars} chars"
    )
    for number, batch in enumerate(batches, start=1):
        print(f"  batch {number}: {len(batch)} block(s)")
        for block in batch:
            preview = " ".join(block.content.split())[:80]
            print(f"      {block.evidence_path}: {preview}...")
    equations = build_equation_blocks(tree, args.include_preamble, stats)
    print()
    print(
        f"Equations: {len(equations)} (copied in Python as {FORMULA_CHUNK_TYPE}, "
        f"no API call each)"
    )
    for block in equations:
        preview = " ".join(block.content.split())[:80]
        print(f"      {block.evidence_path}: {preview}...")
    print()
    if args.vocab.is_file():
        vocab = load_chunk_vocabulary(args.vocab, create=False)
        print(f"Chunk vocabulary: {len(vocab.types)} label(s) in {args.vocab}")
        print(f"  {vocab.render()}")
    else:
        print(
            f"Chunk vocabulary: {args.vocab} does not exist yet; the run would "
            f"create it with the {len(SEED_CHUNK_TYPES)} standard label(s)"
        )
    print()
    print("Dry run: no API calls were made and nothing was written.")


def validate_args(args: argparse.Namespace) -> str | None:
    if args.scan and args.input is not None:
        LOG.warning(
            "--scan ignores the positional path %s: every content tree under "
            "%s is processed instead",
            args.input,
            args.scan_dir,
        )
    if not args.scan and args.input is None:
        return "a path to content_tree.json is required unless --scan is given"
    if args.batch_size < 1:
        return "--batch-size must be at least 1"
    if not 1 <= args.concurrency <= MAX_CALL_CONCURRENCY:
        return (
            f"--concurrency must be between 1 and {MAX_CALL_CONCURRENCY}"
        )
    if not 5 <= args.batch_size <= 10:
        LOG.warning(
            "--batch-size=%d is outside the recommended 5-10 range",
            args.batch_size,
        )
    if not 1 <= args.embed_batch_size <= DEFAULT_EMBED_BATCH_SIZE:
        return (
            f"--embed-batch-size must be between 1 and {DEFAULT_EMBED_BATCH_SIZE}"
        )
    if args.dimension < 1:
        return "--dimension must be positive"
    if args.embed_max_chars < 1 or args.text_max_chars < 1 or args.max_chars < 1:
        return "--max-chars, --text-max-chars and --embed-max-chars must be positive"
    if args.min_chars < 0:
        return "--min-chars must not be negative"
    if args.write_db and "paper" not in args.stages and not args.resume:
        return "--write-db needs the paper stage: the paper row provides the " \
               "paper_id its children are keyed by.  Only --resume can leave " \
               "it out, because then the row is already there to look up"
    if args.resume and args.dry_run:
        return "--resume cannot be combined with --dry-run: a dry run opens " \
               "no database connection, so there is nothing to resume from"
    if args.audit_db and (args.dry_run or args.resume or args.replace or args.scan):
        return "--audit-db writes the extraction report and nothing else: it " \
               "runs no stage and touches no row, so combining it with " \
               "--dry-run/--resume/--replace/--scan would silently ignore " \
               "the other flag"
    if args.no_journal and args.journal_dir is not None:
        return "--no-journal and --journal-dir are mutually exclusive"
    if args.import_journal is not None:
        if args.scan:
            return "--import-journal processes one journal; --scan is not supported"
        if args.dry_run:
            return "--import-journal writes the rows it reads; --dry-run would " \
                   "make the import do nothing"
        if args.journal_dir is not None:
            return "--import-journal names the file to read; --journal-dir has " \
                   "no effect on it"
    return None


def log_cache_stats() -> None:
    """Report hit/miss counts for every cache opened during this run."""
    for root, cache in _CACHES.items():
        stats = cache.stats()
        if stats["hits"] or stats["misses"]:
            LOG.info(
                "LLM cache %s: %d hits, %d misses (%.0f%% hit rate)",
                root,
                stats["hits"],
                stats["misses"],
                100.0 * stats["hits"] / (stats["hits"] + stats["misses"]),
            )


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-7s %(message)s",
        stream=sys.stderr,
    )
    args = parse_args(argv)
    if args.verbose:
        LOG.setLevel(logging.DEBUG)

    problem = validate_args(args)
    if problem:
        LOG.error("%s", problem)
        return 2

    # Batch mode walks the directory and calls run_pipeline once per tree; the
    # single-file mode below is the same function called once.
    if args.scan:
        code = run_scan(args)
        log_cache_stats()
        return code

    assert args.input is not None  # validate_args guarantees it
    try:
        tree = load_content_tree(args.input)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        LOG.error("Cannot read %s: %s", args.input, exc)
        return 2

    code = run_pipeline(tree, args)
    log_cache_stats()
    return code


def journal_path_for(args: argparse.Namespace) -> Path | None:
    """Where this run appends its journal, or None when it is disabled."""
    if args.no_journal:
        return None
    if args.journal_dir is not None:
        return args.journal_dir / JOURNAL_NAME
    stem = getattr(args, "journal_stem", None)
    if not stem and args.input is not None:
        stem = args.input.parent.name
    return Path(__file__).with_name("runs") / (stem or "paper") / JOURNAL_NAME


def import_journal_rows(tree: dict[str, Any], args: argparse.Namespace) -> int:
    """Import a journal without calling the chat model.

    The journal holds the final rows of every completed table and text batch.
    Embeddings are not journalled, so they are recomputed here; the expensive
    chat calls are not repeated.  A journal without a final report marks the
    paper `partial`, because the run that wrote it did not reach its own
    completeness check.
    """
    assert args.import_journal is not None
    state = load_journal(args.import_journal)
    if state is None or state.paper_info is None:
        LOG.error(
            "Journal %s has no paper metadata; the paper stage never "
            "completed, so there is nothing to key the rows to",
            args.import_journal,
        )
        return 2

    experiments = dedupe_experiments(
        [
            row
            for record in state.tables.values()
            for row in (record.get("rows") or [])
        ]
    )
    state.paper_info = strip_nul(state.paper_info)
    experiments = [strip_nul(row) for row in experiments]
    claims, chunks = state.text_rows()
    claims = dedupe_claims([strip_nul(row) for row in claims])
    # Equations are copied out in Python, not journalled: rebuild them from
    # the tree so an import carries the same chunks a normal run would.
    equation_chunks = [
        equation_chunk(block)
        for block in build_equation_blocks(
            tree, args.include_preamble, TextStats()
        )
    ]
    chunks = dedupe_chunks([strip_nul(row) for row in equation_chunks + chunks])
    reports = [
        record["report"]
        for record in state.tables.values()
        if isinstance(record.get("report"), dict)
    ]
    LOG.info(
        "Journal %s: %d table(s), %d experiment row(s), %d claim(s), %d chunk(s)",
        args.import_journal,
        len(state.tables),
        len(experiments),
        len(claims),
        len(chunks),
    )

    if psycopg2 is None or np is None:
        LOG.error("psycopg2 and numpy are required for --import-journal")
        return 2
    embed_api_key = (
        os.getenv("EMBEDDING_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    conn: PgConnection | None = None
    try:
        conn = connect_db(args.dsn, args)
        preflight_schema(conn)
    except Exception as exc:
        LOG.error("Cannot use the database: %s", exc)
        if conn is not None:
            conn.close()
        return 1

    try:
        if args.no_embed:
            for row in list(claims) + list(chunks):
                row["embedding"] = None
            LOG.info("Embedding skipped (--no-embed)")
        else:
            LOG.info("=== embedding ===")
            embed_rows(
                claims,
                chunks,
                args.embedding_model,
                embed_api_key,
                args.embed_batch_size,
                args.embed_max_chars,
                args.dimension,
            )
        resume = None
        if args.resume and not args.replace:
            resume = load_resume_state(
                conn,
                [state.paper_info["title"], tree.get("title")],
                args.user_id,
            )
        report = state.report or {
            "version": REPORT_VERSION,
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "journal-import",
            "units": {
                "tables": len(state.tables),
                "text": len(state.texts),
                "equations": 0,
            },
            "lost_total": 0,
            "lost": [],
            "notes": {"journal_import": True},
            "repair": "imported from a journal; re-run the extraction if rows "
                      "are missing",
        }
        status = args.status if state.report is not None else "partial"
        paper_id, n_experiments, n_claims, n_chunks = write_to_db(
            conn,
            state.paper_info,
            tree,
            experiments,
            claims,
            chunks,
            args.replace,
            status,
            args.dimension,
            resume,
            report,
            user_id=args.user_id,
        )
    except Exception as exc:
        LOG.error("Import rolled back, nothing was written: %s", exc)
        return 1
    finally:
        conn.close()

    LOG.info(
        "Committed: paper_id=%d, %d experiment(s), %d claim(s), %d text chunk(s)",
        paper_id,
        n_experiments,
        n_claims,
        n_chunks,
    )
    return 0


_LLM_HOOKS: dict[tuple[str, int], tuple] = {}


def _llm_hooks(args: argparse.Namespace):
    """Global budget + per-user usage ledger for a write run.

    Cached per process: a --scan imports many trees, and each one must share
    the same pool instead of opening a new one. The process exits when the
    batch is done, so the pool does not need an explicit close here.
    """
    if not getattr(args, "write_db", False):
        return None, None
    key = (str(args.dsn), int(getattr(args, "user_id", 1)))
    if key in _LLM_HOOKS:
        return _LLM_HOOKS[key]
    try:
        from qgent.config import get_settings
        from qgent.db import Database
        from qgent.llm import LLMLimiter, UsageLedger, check_daily_quota

        settings = get_settings()
        concurrency = max(
            1,
            min(
                int(getattr(args, "concurrency", 1) or 1),
                MAX_CALL_CONCURRENCY,
            ),
        )
        # Each in-flight call may hold one connection for the budget check and
        # one for the usage ledger; size the pool so concurrency cannot starve
        # the heartbeat.
        db = Database(args.dsn, 1, concurrency + 2)
        limiter = LLMLimiter(db, settings.llm_requests_per_minute)
        ledger = UsageLedger(
            db,
            key[1],
            "extract",
            settings.llm_input_cost_per_million,
            settings.llm_output_cost_per_million,
        )

        def before() -> None:
            limiter.acquire()
            check_daily_quota(
                db, key[1], settings.max_daily_tokens_per_user
            )

        def usage(value: Any) -> None:
            ledger.record(args.model, value)

        hooks = (before, usage)
    except Exception as exc:
        LOG.warning("LLM budget/ledger disabled: %s", exc)
        hooks = (None, None)
    _LLM_HOOKS[key] = hooks
    return hooks


_CACHES: dict[str, ResponseCache] = {}


def _response_cache(args: argparse.Namespace) -> ResponseCache | None:
    """One cache per process, shared by every paper in a --scan.

    Disabled by --no-cache and by --replace: replacing an extraction exists
    precisely to ask the model again, so serving a stored answer would defeat
    the flag. Entries are keyed by model + full prompt, so a changed prompt,
    vocabulary snapshot or max_tokens misses rather than returning stale text.
    """
    if getattr(args, "no_cache", False) or getattr(args, "replace", False):
        return None
    root = (
        getattr(args, "cache_dir", None)
        or os.getenv("LLM_CACHE_DIR")
        or Path("runs") / "llm_cache"
    )
    resolved = str(Path(root).resolve())
    cache = _CACHES.get(resolved)
    if cache is None:
        cache = _CACHES[resolved] = ResponseCache(root)
        LOG.info("LLM response cache: %s", resolved)
    return cache


def run_pipeline(tree: dict[str, Any], args: argparse.Namespace) -> int:
    """Extract one content tree and, with --write-db, import it.

    Owns everything that follows from a loaded tree: the dependency checks, the
    database connection and its transaction, the three stages and the import.
    The connection is opened here and closed on every exit path, so a scan can
    call this once per paper without the papers sharing a transaction -- one
    failure cannot roll back another paper's committed rows.
    """
    if args.dry_run:
        dry_run(tree, args)
        return 0

    if args.audit_db:
        return run_audit(tree, args)

    if args.import_journal is not None:
        return import_journal_rows(tree, args)

    # dashscope now backs both the chat calls and the embedding calls, so it
    # is required for every run that reaches the model.
    if dashscope is None or Completions is None:
        LOG.error(
            "The 'dashscope' package is required: pip install dashscope"
        )
        return 2

    # Not fatal: json_repair only backs up the strict parser, and without it a
    # malformed answer is retried and then dropped as before.
    if json_repair is None:
        LOG.warning(
            "The 'json_repair' package is not installed, so a malformed model "
            "answer cannot be salvaged: pip install json_repair"
        )

    # The chat model and the embedding model are served by different hosts
    # (the LLM endpoint and DashScope respectively), so they carry separate
    # keys.  The DashScope key stays the shared fallback so a single-key
    # setup, and the --api-key override, keep working.
    llm_api_key = (
        args.api_key
        or os.getenv("LLM_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not llm_api_key:
        LOG.error(
            "No API key. Set LLM_API_KEY (or pass --api-key).\n"
            "  PowerShell:  $env:LLM_API_KEY=\"...\"\n"
            "  CMD:         set LLM_API_KEY=...\n"
            "  Bash:        export LLM_API_KEY=..."
        )
        return 2
    embed_api_key = (
        os.getenv("EMBEDDING_API_KEY")
        or os.getenv("DASHSCOPE_API_KEY")
        or llm_api_key
    )

    if args.resume and args.replace:
        LOG.warning(
            "--replace wins over --resume: the existing paper is deleted and "
            "everything is extracted again"
        )
    resume_enabled = args.resume and not args.replace

    # Connect and validate the schema before spending anything on API calls.
    # --resume reads the database before the first call, so it needs the
    # connection even when nothing will be written.
    conn: PgConnection | None = None
    if args.write_db or args.resume:
        if psycopg2 is None:
            LOG.error(
                "The 'psycopg2' package is required for --write-db and "
                "--resume: pip install psycopg2-binary"
            )
            return 2
        if args.write_db and np is None:
            LOG.error(
                "The 'numpy' package is required for --write-db: "
                "pip install numpy"
            )
            return 2
        try:
            conn = connect_db(args.dsn, args)
            preflight_schema(conn)
        except Exception as exc:
            LOG.error("Cannot use the database: %s", exc)
            if conn is not None:
                conn.close()
            return 1
        LOG.info("Database ready: %s", args.dsn or f"{args.user}@{args.host}/{args.dbname}")

    before_request, on_usage = _llm_hooks(args)
    client = LLMClient(
        base_url=args.base_url,
        api_key=llm_api_key,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_tokens=args.max_tokens,
        enable_thinking=args.enable_thinking,
        before_request=before_request,
        on_usage=on_usage,
        cache=_response_cache(args),
    )
    LOG.info("Using model %s at %s", args.model, args.base_url)

    paper_info: dict[str, Any] | None = None
    experiments: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    stats: TextStats | None = None
    table_stats: Stats | None = None

    stage_list = list(args.stages)

    journal_path = journal_path_for(args)
    journal_state: JournalState | None = None
    journal: Journal | None = None
    if journal_path is not None:
        if args.resume and not args.replace and journal_path.is_file():
            journal_state = load_journal(journal_path)
        journal = Journal(journal_path, resume=journal_state is not None)
        LOG.info(
            "Journal: %s (%s)",
            journal_path,
            "resuming" if journal_state is not None else "new",
        )

    # The existing rows are keyed by the paper title, which the model only
    # names during the paper stage.  When that stage is not part of this run
    # the content tree's title is the only key available, and is enough: the
    # stored title comes from the same tree.
    resume: ResumeState | None = None
    db_resume_state: ResumeState | None = None
    if resume_enabled and "paper" not in stage_list:
        assert conn is not None
        db_resume_state = load_resume_state(
            conn, [tree.get("title")], args.user_id
        )
        resume = merge_resume_states(
            db_resume_state, journal_resume_state(journal_state)
        )
        if journal_state is not None and journal_state.paper_info is not None:
            paper_info = journal_state.paper_info
            LOG.info(
                "Paper metadata reused from journal: title=%r",
                paper_info.get("title"),
            )

    for stage_number, stage in enumerate(stage_list, start=1):
        LOG.info("=== [%d/%d] %s ===", stage_number, len(stage_list), stage)

        try:
            if stage == "paper":
                if journal_state is not None and journal_state.paper_info is not None:
                    paper_info = journal_state.paper_info
                    LOG.info(
                        "Paper metadata reused from journal: title=%r",
                        paper_info.get("title"),
                    )
                else:
                    try:
                        paper_info = extract_metadata(client, tree)
                    except LLMError as exc:
                        # This stage is a single call, so an escaped LLMError
                        # means every call it made failed -- the same event the
                        # other two stages report as APIUnavailableError.  It is
                        # also fatal in a way theirs are not: the paper row is
                        # what keys every child row, so without it nothing can
                        # be written at all.  Raised rather than logged, so the
                        # handling below (nothing written, exit 3) is the one
                        # place that decides.
                        raise APIUnavailableError(
                            f"the paper stage returned no metadata: {exc}"
                        ) from exc
                    if journal is not None:
                        journal.paper(paper_info)
                LOG.info(
                    "Paper: title=%r, domain=%s, %d author(s), %d tag(s)",
                    paper_info["title"],
                    paper_info["domain"],
                    len(paper_info["authors"]),
                    len(paper_info["method_tags"]),
                )
                if resume_enabled:
                    assert conn is not None
                    db_resume_state = load_resume_state(
                        conn,
                        [paper_info["title"], tree.get("title")],
                        args.user_id,
                    )
                    resume = merge_resume_states(
                        db_resume_state, journal_resume_state(journal_state)
                    )

            elif stage == "experiments":
                experiments, reports, table_stats = extract_experiments(
                    client, tree, args, resume, journal
                )

            elif stage == "text":
                claims, chunks, stats = extract_text_layer(
                    client, tree, args, resume, journal
                )
        except APIUnavailableError as exc:
            LOG.error(
                "FATAL: the model API is unusable, so the %s stage produced "
                "nothing.  Aborting without preparing or writing any row: %s",
                stage,
                exc,
            )
            if conn is not None:
                conn.close()
            if journal is not None:
                journal.close()
            return 3

    # A resume replays the units the journal recorded before the previous run
    # died.  New rows win on a conflict (the unit was re-read); the journal
    # supplies the rows for every unit this run deliberately skipped.
    if journal_state is not None:
        # Rows the database already holds stay there; replaying them would
        # insert the same claim/chunk/experiment a second time.  Only the
        # journal-only units (the ones the database does not have) are added.
        db_experiment_paths = (
            db_resume_state.experiment_paths
            if db_resume_state is not None
            else set()
        )
        db_text_paths = (
            db_resume_state.text_paths if db_resume_state is not None else set()
        )
        prior_experiments = [
            row
            for path, record in journal_state.tables.items()
            if path not in db_experiment_paths
            for row in (record.get("rows") or [])
        ]
        prior_claims: list[dict[str, Any]] = []
        prior_chunks: list[dict[str, Any]] = []
        for path, record in journal_state.texts.items():
            if path in db_text_paths:
                continue
            prior_claims.extend(record.get("claims") or [])
            chunk = record.get("chunk")
            if isinstance(chunk, dict):
                prior_chunks.append(chunk)
        experiments = dedupe_experiments(experiments + prior_experiments)
        claims = dedupe_claims(claims + prior_claims)
        chunks = dedupe_chunks(chunks + prior_chunks)
        seen_reports: set[str] = set()
        merged_reports: list[dict[str, Any]] = []
        prior_reports = [
            record["report"]
            for path, record in journal_state.tables.items()
            if path not in db_experiment_paths
            if isinstance(record.get("report"), dict)
        ]
        for report_row in reports + prior_reports:
            path = str(report_row.get("evidence_path") or "")
            if path in seen_reports:
                continue
            seen_reports.add(path)
            merged_reports.append(report_row)
        reports = merged_reports
        LOG.info(
            "Journal replay: %d prior experiment row(s), %d prior claim(s), "
            "%d prior chunk(s)",
            len(prior_experiments),
            len(prior_claims),
            len(prior_chunks),
        )

    if args.no_embed:
        for row in list(claims) + list(chunks):
            row["embedding"] = None
        LOG.info("Embedding skipped (--no-embed)")
    else:
        LOG.info("=== embedding ===")
        embed_rows(
            claims,
            chunks,
            args.embedding_model,
            embed_api_key,
            args.embed_batch_size,
            args.embed_max_chars,
            args.dimension,
        )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if paper_info is not None:
            write_json(args.out_dir / "paper_info.json", paper_info)
        if experiments:
            write_json(args.out_dir / "experiments.json", experiments)
        if reports:
            write_json(args.out_dir / "extraction_reports.json", reports)
        if claims:
            write_json(args.out_dir / "claims.json", claims)
        if chunks:
            write_json(args.out_dir / "text_chunks.json", chunks)
        LOG.info("Wrote the prepared JSON to %s", args.out_dir)

    row_warnings = row_warnings_from_reports(reports)
    print_prepared(
        paper_info,
        experiments,
        claims,
        chunks,
        args.print_rows,
        args.write_db,
        row_warnings,
    )
    if stats is not None:
        dropped = (
            stats.blocks_lost_to_failed_batches
            + stats.unanswered_blocks
            + stats.unlabeled_blocks
        )
        LOG.info(
            "Text stage summary: %d batch(es), %d failed; %d of %d block(s) "
            "dropped, %d chunk(s) and %d claim(s) kept",
            stats.batches,
            stats.failed_batches,
            dropped,
            stats.blocks,
            len(chunks),
            len(claims),
        )
        if dropped:
            LOG.warning(
                "%d block(s) produced no row: %d were in a batch whose call "
                "failed, %d went unanswered by the model, %d came back without "
                "usable labels.  Re-run to retry them.",
                dropped,
                stats.blocks_lost_to_failed_batches,
                stats.unanswered_blocks,
                stats.unlabeled_blocks,
            )

    if not args.write_db:
        if conn is not None:
            conn.close()
        if journal is not None:
            journal.close()
        LOG.info(
            "Done. Nothing was written to the database: review the rows above "
            "(or in %s) before importing them.%s",
            args.out_dir if args.out_dir else "the printed preview",
            "  --resume skipped what the database already holds, so these are "
            "the missing rows only." if resume_enabled else "",
        )
        return 0

    assert conn is not None  # guaranteed by the --write-db preflight above
    # The text stage supplies claims and chunks; without it there are none to
    # write, and the paper is imported with experiments only.
    if paper_info is None:
        # --resume without the paper stage: the row is already in the database,
        # so the only thing the write path needed from that stage was the
        # title -- and that is what the resume lookup just found, at no cost.
        # Topping up a paper is exactly the case where paying for a metadata
        # call to be told a title the database already holds is waste.
        if resume is None or resume.paper_id is None:
            LOG.error(
                "--write-db needs the paper stage to produce paper_info, or "
                "--resume against a paper that is already in the database"
            )
            conn.close()
            return 2
        paper_info = {
            "title": resume.matched_title or tree.get("title") or "",
            "authors": [],
            "abstract": None,
            "domain": None,
            "method_tags": [],
        }
        LOG.info("Resuming without the paper stage; paper_info comes from %r", paper_info["title"])
    if args.no_embed:
        LOG.warning(
            "--no-embed: claims and text chunks will be inserted with "
            "embedding=NULL"
        )

    # Assembled from the stages' own counters and per-table reports, not from a
    # second pass over the data: the stages already know what they lost, and a
    # separate audit could only disagree with them.  Losses this run never got
    # to look at are inherited from the old report, so a resume run cannot
    # quietly downgrade a paper it did not finish checking.
    report = build_extraction_report(
        mode="resume" if resume is not None else "import",
        units_attempted=len(reports),
        text_units=stats.blocks if stats is not None else 0,
        equations=stats.equations if stats is not None else 0,
        stats=table_stats or Stats(),
        text_stats=stats or TextStats(),
        table_reports=reports,
        carried=carry_forward_lost(
            resume.previous_lost if resume is not None else (),
            attempted_units(reports, chunks, stats),
        ),
        previous_lost=resume.previous_lost if resume is not None else (),
    )
    if journal is not None:
        journal.report(report)

    try:
        paper_id, n_experiments, n_claims, n_chunks = write_to_db(
            conn,
            paper_info,
            tree,
            experiments,
            claims,
            chunks,
            args.replace,
            args.status,
            args.dimension,
            resume,
            report,
            user_id=args.user_id,
        )
    except Exception as exc:
        LOG.error("Import rolled back, nothing was written: %s", exc)
        return 1
    finally:
        conn.close()
        if journal is not None:
            journal.close()

    LOG.info(
        "Committed: paper_id=%d, %d experiment(s), %d claim(s), %d text chunk(s)",
        paper_id,
        n_experiments,
        n_claims,
        n_chunks,
    )
    log_extraction_report(report)
    # A resume whose every call failed is not the same event as a first import
    # whose every call failed: the rows that were already there are untouched,
    # and the report now says what did not get in.  The exit code still tells a
    # caller the API looked unusable, which is what it would want to know.
    if reports and all(entry.get("error") for entry in reports):
        LOG.error(
            "Every table call failed on this run; the failures are recorded "
            "and the paper's other rows are unchanged"
        )
        return 3
    if stats is not None and stats.batches and stats.failed_batches == stats.batches:
        LOG.error(
            "Every text batch failed on this run; the failures are recorded "
            "and the paper's other rows are unchanged"
        )
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
