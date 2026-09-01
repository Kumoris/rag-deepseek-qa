from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(marker: str = ".env.example") -> Path:
    current = Path(__file__).resolve()

    for parent in current.parents:
        if (parent / marker).exists():
            return parent

    return current.parents[3]


PROJECT_ROOT = find_project_root()
ENV_FILE = PROJECT_ROOT / ".env"
SUPPORTED_EMBEDDING_MODEL = "BAAI/bge-m3"
SUPPORTED_EMBEDDING_DIMENSION = 1024


def resolve_project_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings(BaseSettings):
    app_name: str = "DeepSeek RAG QA"
    app_version: str = "0.1.0"
    env: str = "development"

    deepseek_api_docs_url: str = "https://api-docs.deepseek.com/zh-cn/"
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_chat_model: str = "deepseek-v4-flash"
    embedding_model: str = SUPPORTED_EMBEDDING_MODEL
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    chroma_persist_dir: str = "./data/chroma"
    upload_dir: str = "./data/uploads"
    parsed_dir: str = "./data/parsed"
    chunks_dir: str = "./data/chunks"
    documents_metadata_path: str = "./data/documents/metadata.json"
    conversation_db_path: str = "data/conversations.sqlite3"
    conversation_list_default_limit: int = 20
    conversation_list_max_limit: int = 100
    conversation_messages_default_limit: int = 100
    conversation_messages_max_limit: int = 200
    rag_logs_enabled: bool = True
    rag_log_content_enabled: bool = False
    rag_logs_api_enabled: bool = False
    rag_logs_path: str = "data/logs/rag_logs.jsonl"
    rag_logs_max_answer_chars: int = 4000
    rag_logs_max_source_preview_chars: int = 300
    rag_logs_list_default_limit: int = 50
    rag_logs_list_max_limit: int = 200

    max_upload_size_mb: int = Field(default=20, gt=0)

    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=120, ge=0)

    retrieval_top_n: int = Field(default=20, gt=0)
    rerank_top_k: int = Field(default=5, gt=0)
    rerank_enabled: bool = True
    retrieval_max_distance: float | None = Field(default=None, ge=0)
    rerank_min_score: float | None = None

    query_condense_enabled: bool = True
    query_condense_history_turns: int = Field(default=6, ge=0)
    query_condense_model: str = "deepseek-v4-flash"

    rag_temperature: float = Field(default=0.2, ge=0, le=2)
    rag_max_tokens: int = Field(default=2048, gt=0)

    query_condense_temperature: float = Field(default=0.0, ge=0, le=2)
    query_condense_max_tokens: int = Field(default=256, gt=0)

    rag_allow_unsafe_sources: bool = False
    rag_require_valid_citations: bool = True
    expose_internal_error_detail: bool = False

    backend_cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )


    @model_validator(mode="after")
    def validate_related_settings(self) -> Settings:
        if self.chunk_size <= self.chunk_overlap:
            raise ValueError("chunk_size must be greater than chunk_overlap")
        if self.embedding_model != SUPPORTED_EMBEDDING_MODEL:
            raise ValueError(
                f"embedding_model must be {SUPPORTED_EMBEDDING_MODEL}; "
                "use a versioned collection before changing embedding models"
            )
        return self
    @property
    def chroma_persist_path(self) -> Path:
        return resolve_project_path(self.chroma_persist_dir)

    @property
    def upload_path(self) -> Path:
        return resolve_project_path(self.upload_dir)

    @property
    def parsed_path(self) -> Path:
        return resolve_project_path(self.parsed_dir)

    @property
    def chunks_path(self) -> Path:
        return resolve_project_path(self.chunks_dir)

    @property
    def documents_metadata_file(self) -> Path:
        return resolve_project_path(self.documents_metadata_path)

    @property
    def documents_metadata_dir(self) -> Path:
        return self.documents_metadata_file.parent

    @property
    def conversation_db_file(self) -> Path:
        return resolve_project_path(self.conversation_db_path)

    @property
    def conversation_db_dir(self) -> Path:
        return self.conversation_db_file.parent

    @property
    def rag_logs_file(self) -> Path:
        return resolve_project_path(self.rag_logs_path)

    @property
    def rag_logs_dir(self) -> Path:
        return self.rag_logs_file.parent

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.backend_cors_origins.split(",")
            if origin.strip()
        ]


def ensure_runtime_directories(settings: Settings) -> None:
    runtime_dirs = [
        settings.upload_path,
        settings.parsed_path,
        settings.chunks_path,
        settings.chroma_persist_path,
        settings.documents_metadata_dir,
        settings.conversation_db_dir,
        settings.rag_logs_dir,
    ]

    for directory in runtime_dirs:
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(f"Failed to create runtime directory: {directory}") from exc


@lru_cache
def get_settings() -> Settings:
    return Settings()



