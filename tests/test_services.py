import pytest
from langchain_core.vectorstores import InMemoryVectorStore

from backend.config import Settings
from backend.services import build_services


def settings(**overrides):
    return Settings(secret_key="x", **overrides)


def test_openai_models_are_built_from_settings():
    services = build_services(
        settings(llm_provider="openai", openai_api_key="fake", chat_model="some-chat-model")
    )
    assert type(services.llm).__name__ == "ChatOpenAI"
    assert type(services.embeddings).__name__ == "OpenAIEmbeddings"
    assert services.embeddings.model == "text-embedding-3-small"
    # No Astra settings, so vectors stay in memory.
    assert isinstance(services.store, InMemoryVectorStore)


def test_gemini_models_are_built_from_settings():
    services = build_services(
        settings(
            llm_provider="gemini",
            google_api_key="fake",
            chat_model="some-chat-model",
            embedding_model="some-embedding-model",
        )
    )
    assert type(services.llm).__name__ == "ChatGoogleGenerativeAI"
    assert type(services.embeddings).__name__ == "GoogleGenerativeAIEmbeddings"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"llm_provider": "openai"}, "OPENAI_API_KEY"),
        ({"llm_provider": "gemini"}, "GOOGLE_API_KEY"),
        ({"llm_provider": "openai", "openai_api_key": "fake"}, "CHAT_MODEL"),
        (
            {"llm_provider": "gemini", "google_api_key": "fake", "chat_model": "m"},
            "EMBEDDING_MODEL",
        ),
        ({"llm_provider": "llama"}, "LLM_PROVIDER"),
    ],
)
def test_missing_settings_are_reported_by_name(overrides, message):
    with pytest.raises(RuntimeError, match=message):
        build_services(settings(**overrides))
