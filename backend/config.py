from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./essay_grading.db"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL_NAME: str = "qwen2.5:1.5b"
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    CONFIDENCE_THRESHOLD: float = 0.75
    API_BASE_URL: str = "http://localhost:8000"

    DOCTOR_PASSWORD: str = ""
    TA_ADMIN_PASSWORD: str = ""

    class Config:
        env_file = ".env"


settings = Settings()