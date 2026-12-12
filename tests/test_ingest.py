import io

import pytest

from backend.ingest import UnreadablePdf, chunk_pages, extract_pages, ingest_pdf

from .conftest import SAMPLE_PDFS


def test_chunks_keep_their_page_and_owner():
    pages = ["alpha " * 300, "", "beta " * 300]
    chunks = chunk_pages(
        pages, filename="notes.pdf", user_id=7, doc_id=3, chunk_size=400, chunk_overlap=80
    )

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.page_content) <= 400
        assert chunk.metadata["user_id"] == 7
        assert chunk.metadata["doc_id"] == 3
        assert chunk.metadata["filename"] == "notes.pdf"
        # A chunk never mixes text from two pages.
        word = "alpha" if chunk.metadata["page"] == 1 else "beta"
        assert chunk.metadata["page"] in (1, 3)
        assert word in chunk.page_content
        assert ("beta" if word == "alpha" else "alpha") not in chunk.page_content


def test_neighbouring_chunks_overlap():
    words = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_pages(
        [words], filename="a.pdf", user_id=1, doc_id=1, chunk_size=300, chunk_overlap=100
    )
    first, second = chunks[0].page_content, chunks[1].page_content
    assert set(first.split()) & set(second.split())


def test_extract_pages_reads_every_page():
    with open(SAMPLE_PDFS / "pdf4testing.pdf", "rb") as handle:
        pages = extract_pages(handle)
    assert len(pages) == 6
    assert "Systematic Literature Reviews" in pages[0]


def test_not_a_pdf_is_rejected():
    with pytest.raises(UnreadablePdf):
        extract_pages(io.BytesIO(b"this is not a pdf"))


def test_whole_document_is_indexed(store):
    """Every chunk is stored. The old version silently kept only the first 50."""
    with open(SAMPLE_PDFS / "awsgsg-intro.pdf", "rb") as handle:
        pages, chunks = ingest_pdf(
            handle, filename="awsgsg-intro.pdf", user_id=1, doc_id=1, store=store
        )
    assert pages == 32
    assert chunks > 50
    assert len(store.store) == chunks
    stored_pages = {entry["metadata"]["page"] for entry in store.store.values()}
    assert max(stored_pages) >= 30
