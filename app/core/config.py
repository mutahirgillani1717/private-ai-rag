from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App Settings
    APP_NAME: str = "Private AI Document Intelligence"
    APP_ENV: str = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000

    # Storage Paths
    UPLOAD_DIR: str = "data/uploads"
    VECTOR_DB_DIR: str = "data/vectordb"
    COLLECTION_NAME: str = "enterprise_docs"

    # Local LLM (Ollama)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:3b"
    LLM_TEMPERATURE: float = 0.2

    # Local Embeddings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Chunking & Retrieval
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K: int = 5
    HYBRID_ALPHA: float = 0.5

    @property
    def upload_path(self) -> Path:
        path = Path(self.UPLOAD_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def vectordb_path(self) -> Path:
        path = Path(self.VECTOR_DB_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache()
def get_settings() -> Settings:
    return Settings()
