"""Shared test helpers. Nothing here touches the network: the chat model is
scripted, the embeddings are computed locally and the vector store is in memory.
"""

from pathlib import Path

import pytest
from langchain_core.language_models import SimpleChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import Field

from backend.app import create_app
from backend.config import Settings
from backend.services import Services
from evaluation.baseline import WordHashEmbeddings

SAMPLE_PDFS = Path(__file__).resolve().parent.parent / "sample_pdfs"


class ScriptedChat(SimpleChatModel):
    """Replies with the given answers in order and records every prompt.

    Fails the test if the code calls the model more often than expected.
    """

    responses: list[str]
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-chat"

    def _call(self, messages, stop=None, run_manager=None, **kwargs) -> str:
        self.prompts.append(messages[-1].content)
        if len(self.prompts) > len(self.responses):
            raise AssertionError("The model was called more often than expected.")
        return self.responses[len(self.prompts) - 1]


@pytest.fixture
def store():
    return InMemoryVectorStore(WordHashEmbeddings())


@pytest.fixture
def make_app(tmp_path, store):
    """Build an app whose chat model gives the listed replies."""

    def _make(responses=()):
        llm = ScriptedChat(responses=list(responses))
        settings = Settings(
            secret_key="test-secret", database_path=str(tmp_path / "test.db")
        )
        services = Services(embeddings=store.embeddings, llm=llm, store=store)
        app = create_app(settings=settings, services=services)
        app.config["TESTING"] = True
        return app, llm

    return _make


def sign_up(client, username, password="correct-horse"):
    """Register and log in, leaving the client with a session cookie."""
    client.post("/register", data={"username": username, "password": password})
    return client.post("/login", data={"username": username, "password": password})


def upload(client, name="pdf4testing.pdf"):
    with open(SAMPLE_PDFS / name, "rb") as handle:
        return client.post(
            "/upload",
            data={"file": (handle, name)},
            content_type="multipart/form-data",
        )
