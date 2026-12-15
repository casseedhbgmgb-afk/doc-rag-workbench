from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Doc RAG Workbench API"
    database_url: str = "postgresql+asyncpg://rag_user:rag_password@localhost:5432/rag_db"
    redis_url: str = "redis://localhost:6379/0"
    upload_dir: str = "./data/uploads"
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_dim: int = 1536
    default_top_k: int = 5

    # OpenAI-compatible LLM settings (supports DeepSeek, Qwen, Zhipu, OpenAI, Ollama, etc.)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2

    @property
    def upload_path(self) -> Path:
        path = Path(self.upload_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
