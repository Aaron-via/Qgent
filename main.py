#!/usr/bin/env python3
"""Qgent web entrypoint.

The service itself lives in `qgent/`; this file stays thin so both
`python main.py` and `uvicorn main:app` keep working. The extraction pipeline
and the agent remain the standalone modules they were.
"""

from __future__ import annotations

from qgent.api import create_app
from qgent.config import get_settings

app = create_app()


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
