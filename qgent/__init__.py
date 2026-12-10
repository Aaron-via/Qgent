"""Qgent service layer.

The extraction pipeline and the agent stay in their original top-level files;
this package adds the parts a long-running service needs: typed configuration,
a connection pool, durable tasks, sessions with persisted history, auth,
rate limiting and the HTTP app.
"""

__version__ = "0.2.0"
