"""Text extraction: pypdfium2 for PDF (page by page), MarkItDown for HTML and Office files, UTF-8 for plain text.

Uploads are untrusted. MarkItDown's plug-ins stay off and it is only given bytes, never a URL. Office files are zip
archives, and MarkItDown's own archive limits do not reach the libraries it calls, so sizes are checked here first.
"""

from __future__ import annotations

import io
import zipfile

import pypdfium2 as pdfium
from markitdown import MarkItDown, MarkItDownException, ResourceLimitExceeded, StreamInfo

from agentic_rag.core.errors import DocumentEmpty, DocumentParseFailed, LimitExceeded
from agentic_rag.core.models import ParsedDocument

__all__ = ["MarkItDownParser", "PdfParser", "TextParser"]

# Uncompressed sizes. The Office libraries need many times the XML size in memory, so one large part is enough to hurt.
_MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
_MAX_MEMBER_BYTES = 8 * 1024 * 1024


class TextParser:
    extensions = frozenset({".txt", ".md", ".rst", ".csv"})
    version = "text-1"

    def parse(self, data: bytes, *, extension: str) -> ParsedDocument:
        if b"\x00" in data:
            raise DocumentParseFailed("the file is binary, not text")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseFailed("the file is not valid UTF-8") from exc
        return _not_empty(ParsedDocument(text=text))


class PdfParser:
    extensions = frozenset({".pdf"})
    version = "pypdfium2-1"

    def __init__(self, *, max_pages: int) -> None:
        self._max_pages = max_pages

    def parse(self, data: bytes, *, extension: str) -> ParsedDocument:
        try:
            with pdfium.PdfDocument(data) as document:
                if len(document) > self._max_pages:
                    raise LimitExceeded(details={"max_pages": self._max_pages})
                pages = tuple(self._page_text(document, number) for number in range(len(document)))
        except pdfium.PdfiumError as exc:  # damaged, encrypted, or not a PDF
            raise DocumentParseFailed() from exc
        if not any(pages):
            raise DocumentEmpty("the PDF has no extractable text (it may be scanned)")
        return ParsedDocument(text="\n\n".join(filter(None, pages)), pages=pages)

    @staticmethod
    def _page_text(document: pdfium.PdfDocument, number: int) -> str:
        page = document[number]
        text_page = page.get_textpage()
        try:
            return str(text_page.get_text_range()).replace("\r\n", "\n").strip()
        finally:
            text_page.close()
            page.close()


class MarkItDownParser:
    """HTML, Word, PowerPoint and Excel to Markdown, which keeps headings, lists and tables readable."""

    _OFFICE = frozenset({".docx", ".pptx", ".xlsx"})
    extensions = _OFFICE | {".html", ".htm"}
    version = "markitdown-1"

    def __init__(self) -> None:
        self._converter = MarkItDown(enable_plugins=False)

    def parse(self, data: bytes, *, extension: str) -> ParsedDocument:
        # MarkItDown reads a file it does not recognise as plain text; a damaged upload has to fail instead.
        if extension in self._OFFICE:
            _check_archive(data)
        elif b"\x00" in data:
            raise DocumentParseFailed("the file is binary, not HTML")
        try:
            result = self._converter.convert_stream(io.BytesIO(data), stream_info=StreamInfo(extension=extension))
        except ResourceLimitExceeded as exc:
            raise LimitExceeded() from exc
        except MarkItDownException as exc:
            raise DocumentParseFailed() from exc
        return _not_empty(ParsedDocument(text=result.markdown))


def _check_archive(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            sizes = [member.file_size for member in archive.infolist()]
    except zipfile.BadZipFile as exc:
        raise DocumentParseFailed("the file is not a valid Office document") from exc
    if sum(sizes) > _MAX_ARCHIVE_BYTES or max(sizes, default=0) > _MAX_MEMBER_BYTES:
        raise LimitExceeded(details={"max_uncompressed_bytes": _MAX_ARCHIVE_BYTES})


def _not_empty(document: ParsedDocument) -> ParsedDocument:
    if not document.text.strip():
        raise DocumentEmpty()
    return document
