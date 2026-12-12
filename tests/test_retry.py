import pytest
from langchain_core.documents import Document

from backend import ingest, retry
from backend.retry import call_with_retry, is_rate_limit, suggested_wait


class RateLimited(Exception):
    def __init__(self, wait="20.5"):
        super().__init__(f"429 RESOURCE_EXHAUSTED. Please retry in {wait}s.")


@pytest.fixture
def sleeps(monkeypatch):
    """Record the waits instead of actually sleeping."""
    waited = []
    monkeypatch.setattr(retry.time, "sleep", waited.append)
    return waited


def test_recognises_rate_limit_errors():
    assert is_rate_limit(RateLimited())
    assert is_rate_limit(Exception("Rate limit reached for requests"))
    assert not is_rate_limit(ValueError("bad input"))
    # Out of credit is a billing problem, not a rate limit: waiting won't help.
    assert not is_rate_limit(
        Exception("402 RESOURCE_EXHAUSTED. Your prepayment credits are depleted.")
    )
    assert suggested_wait(RateLimited("20.5")) == 20.5
    assert suggested_wait(Exception("429 too many requests")) is None


def test_waits_as_long_as_asked_then_succeeds(sleeps):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RateLimited("20.5")
        return "done"

    assert call_with_retry(flaky) == "done"
    assert len(calls) == 3
    assert sleeps == [21.5, 21.5]


def test_backs_off_when_no_wait_is_given(sleeps):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 4:
            raise Exception("429 too many requests")
        return "done"

    assert call_with_retry(flaky, first_wait=5) == "done"
    assert sleeps == [5, 10, 20]


def test_gives_up_after_the_last_attempt(sleeps):
    def always_limited():
        raise RateLimited()

    with pytest.raises(RateLimited):
        call_with_retry(always_limited, attempts=3)
    assert len(sleeps) == 2


def test_other_errors_are_not_retried(sleeps):
    def broken():
        raise ValueError("bad input")

    with pytest.raises(ValueError):
        call_with_retry(broken)
    assert sleeps == []


def chunks(count):
    return [
        Document(page_content=f"chunk {i}", metadata={"user_id": 1, "page": 1})
        for i in range(count)
    ]


def test_chunks_are_stored_in_batches_through_a_rate_limit(store, sleeps, monkeypatch):
    monkeypatch.setattr(ingest, "BATCH_SIZE", 10)
    real_add = store.add_documents
    batch_sizes = []

    def add(documents):
        batch_sizes.append(len(documents))
        if len(batch_sizes) == 2:  # the second request is refused once
            raise RateLimited("3")
        return real_add(documents)

    monkeypatch.setattr(store, "add_documents", add)

    ingest.add_chunks(store, chunks(25))

    assert batch_sizes == [10, 10, 10, 5]  # the refused batch was sent again
    assert sleeps == [4.0]
    assert len(store.store) == 25


def test_failed_upload_leaves_nothing_behind(store, sleeps, monkeypatch):
    monkeypatch.setattr(ingest, "BATCH_SIZE", 10)
    real_add = store.add_documents
    calls = []

    def add(documents):
        calls.append(1)
        if len(calls) >= 2:
            raise ValueError("vector store is down")
        return real_add(documents)

    monkeypatch.setattr(store, "add_documents", add)

    with pytest.raises(ValueError):
        ingest.add_chunks(store, chunks(25))

    assert len(store.store) == 0  # the first batch was removed again
