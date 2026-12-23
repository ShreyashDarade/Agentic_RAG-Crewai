"""Splits documents with LangChain's ``RecursiveCharacterTextSplitter``: paragraphs, lines, sentences, then words."""

from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.core.models import Chunk, ParsedDocument

__all__ = ["RecursiveChunker"]


class RecursiveChunker:
    """A chunk never spans two pages, so a citation always has one page number."""

    def __init__(self, *, max_chars: int, overlap_chars: int) -> None:
        self.max_chars = max_chars
        self.version = f"langchain-recursive-1/{max_chars}/{overlap_chars}"
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chars, chunk_overlap=overlap_chars, separators=["\n\n", "\n", ". ", " ", ""]
        )

    def chunk(self, document: ParsedDocument, *, document_id: str, document_name: str) -> list[Chunk]:
        pages: list[tuple[int | None, str]] = [(None, document.text)]
        if document.pages:
            pages = list(enumerate(document.pages, start=1))
        pieces = [(page, piece) for page, text in pages for piece in self._splitter.split_text(text)]
        return [
            Chunk(
                id=self._chunk_id(document_id, index),
                document_id=document_id,
                index=index,
                text=piece,
                document_name=document_name,
                page=page,
            )
            for index, (page, piece) in enumerate(pieces)
        ]

    def _chunk_id(self, document_id: str, index: int) -> str:
        return "ch_" + hashlib.sha256(f"{document_id}:{index}:{self.version}".encode()).hexdigest()[:32]
