"""Settings for the app. Everything secret comes from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    secret_key: str
    database_path: str = "instance/rag.db"

    # Which company's models to use: "openai" or "gemini".
    llm_provider: str = "openai"
    openai_api_key: str = ""
    google_api_key: str = ""
    chat_model: str = ""
    # Empty means the provider's default (OpenAI only; Gemini needs it set).
    embedding_model: str = ""

    # Leave the two Astra values empty to keep vectors in memory (local runs only).
    astra_api_endpoint: str = ""
    astra_token: str = ""
    astra_collection: str = "rag_documents"

    chunk_size: int = 800
    chunk_overlap: int = 200
    top_k: int = 4
    max_rewrites: int = 1
    max_upload_mb: int = 20


def load_settings(require_secret_key: bool = True) -> Settings:
    secret_key = os.environ.get("SECRET_KEY", "")
    if require_secret_key and not secret_key:
        raise RuntimeError(
            "SECRET_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return Settings(
        secret_key=secret_key,
        database_path=os.environ.get("DATABASE_PATH", "instance/rag.db"),
        llm_provider=os.environ.get("LLM_PROVIDER", "openai").strip().lower(),
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        google_api_key=os.environ.get("GOOGLE_API_KEY", ""),
        chat_model=os.environ.get("CHAT_MODEL", ""),
        embedding_model=os.environ.get("EMBEDDING_MODEL", ""),
        astra_api_endpoint=os.environ.get("ASTRA_DB_API_ENDPOINT", ""),
        astra_token=os.environ.get("ASTRA_DB_APPLICATION_TOKEN", ""),
        astra_collection=os.environ.get("ASTRA_DB_COLLECTION", "rag_documents"),
    )
