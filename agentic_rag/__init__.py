"""Question answering over your documents, with citations.

``Client`` and ``AsyncClient`` call a running server; ``agentic-rag serve`` starts one.
"""

from agentic_rag.client import AsyncClient, Client, RetryPolicy

__all__ = ["AsyncClient", "Client", "RetryPolicy"]
