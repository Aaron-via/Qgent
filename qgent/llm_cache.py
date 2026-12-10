"""Content-addressed on-disk cache for extraction LLM responses.

Extraction runs at temperature 0, so the same model, prompt and limits should
produce the same answer. Keying the cache on exactly that tuple means a
crash-resume or an accidental rerun costs nothing, while a changed prompt (or
a grown chunk-type vocabulary embedded in it) misses cleanly instead of
serving a stale answer.

Only successful completions are stored. One JSON object per key, sharded by
the first two hex digits so no directory grows unbounded; writes go through a
temporary file and ``os.replace`` so a concurrent reader never sees a
half-written entry.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Bump when the meaning of a cache entry changes (for example if completions
# start being stored before post-processing). Old entries then miss instead of
# being misinterpreted, and can be deleted at leisure.
CACHE_VERSION = 1


def cache_key(
    *,
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
    extra: dict[str, Any] | None = None,
) -> str:
    """Hash everything that can change the completion.

    The whole prompt is part of the key, not a paper identifier: the
    vocabulary snapshot, batched blocks and corrective retry suffix all live
    in the prompt, and any of them changing must produce a different key.
    """
    payload = json.dumps(
        {
            "version": CACHE_VERSION,
            "model": model,
            "system": system,
            "user": user,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra": extra or {},
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    """A small JSON-per-entry store that is safe to share across threads."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key[2:]}.json"

    def get(self, key: str) -> str | None:
        """Return the cached completion, or None on a miss or a bad entry."""
        content: str | None = None
        try:
            item = json.loads(self.path_for(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            item = None
        if (
            isinstance(item, dict)
            and item.get("version") == CACHE_VERSION
            and isinstance(item.get("content"), str)
        ):
            content = item["content"]
        with self._lock:
            if content is None:
                self.misses += 1
            else:
                self.hits += 1
        return content

    def put(self, key: str, content: str, *, model: str) -> bool:
        """Store a completion. Returns False if the file could not be written.

        A read-only or full disk must not fail an extraction that already has
        the answer in hand, so I/O errors are reported rather than raised.
        """
        path = self.path_for(key)
        record = {
            "version": CACHE_VERSION,
            "model": model,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "content": content,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(
                dir=path.parent, prefix=".tmp-", suffix=".json"
            )
        except OSError:
            return False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return False
        return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses}