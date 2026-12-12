"""The three outside pieces the app needs: an embedding model, a chat model and
a vector store. Built once from the settings; tests pass in fakes instead.
"""

import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from .config import Settings
from .retry import call_with_retry

log = logging.getLogger(__name__)


@dataclass
class Services:
    embeddings: Embeddings
    llm: BaseChatModel
    store: VectorStore


OPENAI_DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def _api_key(settings: Settings) -> str:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        return settings.openai_api_key
    if settings.llm_provider == "gemini":
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set.")
        return settings.google_api_key
    raise RuntimeError(
        f"LLM_PROVIDER must be 'openai' or 'gemini', not {settings.llm_provider!r}."
    )


def build_embeddings(settings: Settings) -> Embeddings:
    key = _api_key(settings)
    # The provider packages are imported here so the rest of the code, and the
    # tests, can load this module without them being configured.
    if settings.llm_provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if not settings.embedding_model:
            raise RuntimeError(
                "EMBEDDING_MODEL is not set (the Gemini embedding model to use)."
            )
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model, google_api_key=key
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=settings.embedding_model or OPENAI_DEFAULT_EMBEDDING_MODEL, api_key=key
    )


def build_chat_model(settings: Settings) -> BaseChatModel:
    key = _api_key(settings)
    if not settings.chat_model:
        raise RuntimeError("CHAT_MODEL is not set (the chat model to use).")
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=key)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.chat_model, api_key=key)


def build_services(settings: Settings) -> Services:
    embeddings = build_embeddings(settings)
    llm = build_chat_model(settings)

    if settings.astra_api_endpoint and settings.astra_token:
        from langchain_astradb import AstraDBVectorStore

        store: VectorStore = AstraDBVectorStore(
            collection_name=settings.astra_collection,
            embedding=embeddings,
            api_endpoint=settings.astra_api_endpoint,
            token=settings.astra_token,
        )
    else:
        log.warning(
            "Astra DB is not configured, so vectors are kept in memory "
            "and are lost when the server stops."
        )
        store = InMemoryVectorStore(embeddings)

    return Services(embeddings=embeddings, llm=llm, store=store)


def search(store: VectorStore, query: str, user_id: int, k: int) -> list[Document]:
    """Top-k chunks for a query, limited to one user's documents.

    Every chunk is stored with the uploader's user_id in its metadata, and the
    filter is applied inside the vector store, so one user's question can never
    pull up another user's text.
    """
    if isinstance(store, InMemoryVectorStore):
        # The in-memory store takes a function as its filter.
        def run() -> list[Document]:
            return store.similarity_search(
                query, k=k, filter=lambda doc: doc.metadata.get("user_id") == user_id
            )
    else:
        def run() -> list[Document]:
            return store.similarity_search(query, k=k, filter={"user_id": user_id})

    # Searching embeds the query first, which can hit the provider's rate limit.
    return call_with_retry(run)
