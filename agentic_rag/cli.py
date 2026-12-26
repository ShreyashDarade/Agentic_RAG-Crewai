"""Command line: ``agentic-rag serve`` runs the HTTP API, ``agentic-rag worker`` runs queued uploads."""

from __future__ import annotations

from importlib.metadata import version
from typing import Annotated

import typer

from agentic_rag.core.errors import ConfigurationError

__all__ = ["app"]

app = typer.Typer(name="agentic-rag", no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(version("agentic-rag"))
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_print_version, is_eager=True)] = False,
) -> None:
    """Question answering over your documents. Configured with AGENTIC_RAG_* environment variables."""


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API."""
    from agentic_rag.api.server import run_server

    try:
        run_server(host, port)
    except ConfigurationError as exc:
        _exit_with(exc)


@app.command()
def worker() -> None:
    """Index queued uploads. Needs AGENTIC_RAG_REDIS_URL; run as many as you like."""
    from agentic_rag.worker import run_worker

    try:
        run_worker()
    except ConfigurationError as exc:
        _exit_with(exc)


def _exit_with(error: ConfigurationError) -> None:
    typer.echo(f"configuration error: {error}", err=True)
    raise typer.Exit(2)


if __name__ == "__main__":
    app()
 