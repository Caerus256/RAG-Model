"""Turning an uploaded PDF into chunks in the vector store."""

from typing import BinaryIO

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .retry import call_with_retry

# Chunks are embedded and stored this many at a time, so one large PDF doesn't
# turn into a single burst of requests that trips the provider's rate limit.
BATCH_SIZE = 50


class UnreadablePdf(ValueError):
    """The file is not a PDF we can get text out of."""


def extract_pages(stream: BinaryIO) -> list[str]:
    """Text of each page, in order. Pages without text come back as ''."""
    try:
        reader = PdfReader(stream)
        return [(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, ValueError, OSError) as exc:
        raise UnreadablePdf("Could not read that file as a PDF.") from exc


def chunk_pages(
    pages: list[str],
    *,
    filename: str,
    user_id: int,
    doc_id: int,
    chunk_size: int = 800,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split each page into overlapping chunks.

    Pages are split one at a time so every chunk belongs to exactly one page.
    That page number is what the answer cites later.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        for piece in splitter.split_text(text):
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "user_id": user_id,
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": page_number,
                    },
                )
            )
    return chunks


def add_chunks(store: VectorStore, chunks: list[Document]) -> None:
    """Store the chunks batch by batch. If a batch fails for good, remove the
    batches already stored, so a failed upload leaves nothing behind."""
    stored_ids: list[str] = []
    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            stored_ids += call_with_retry(lambda: store.add_documents(batch))
    except Exception:
        if stored_ids:
            store.delete(ids=stored_ids)
        raise


def ingest_pdf(
    stream: BinaryIO,
    *,
    filename: str,
    user_id: int,
    doc_id: int,
    store: VectorStore,
    chunk_size: int = 800,
    chunk_overlap: int = 200,
) -> tuple[int, int]:
    """Read, chunk, embed and store one PDF. Returns (pages, chunks)."""
    pages = extract_pages(stream)
    chunks = chunk_pages(
        pages,
        filename=filename,
        user_id=user_id,
        doc_id=doc_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise UnreadablePdf(
            "No text found in that PDF. Scanned PDFs are not supported."
        )
    add_chunks(store, chunks)
    return len(pages), len(chunks)
