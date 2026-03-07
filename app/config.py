"""
Configuration settings for the Teacher Agent application.
Loads settings from environment variables.
"""
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # OpenAI LLM Settings
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4o-mini"
    
    # Qdrant Vector Database Settings
    QDRANT_URL: str | None = None
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_API_KEY: str | None = None
    
    # MongoDB Settings
    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "teacher_agent"
    
    # OpenAI Embedding Model Settings
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536
    
    # Demo Teacher ID (fixed for demo purposes)
    DEMO_TEACHER_ID: str = "teacher_demo_001"
    
    # Session Settings
    SESSION_TIMEOUT_HOURS: int = 24
    
    # Retrieval Settings
    MAX_CHUNKS_PER_LO: int = 5
    MAX_TOTAL_CHUNKS: int = 20
    
    # Qdrant Collection Names
    COLLECTION_BOOK_CHUNKS: str = "book_chunks"
    COLLECTION_LO_EMBEDDINGS: str = "lo_embeddings"
    QDRANT_ASSESSMENTS_COLLECTION: str = "assessments"
    
    # MongoDB Collection Names
    MONGO_COLLECTION_SESSIONS: str = "sessions"
    MONGO_COLLECTION_LOS: str = "learning_outcomes"
    MONGO_COLLECTION_ASSESSMENTS: str = "assessments"
    
    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


settings = get_settings()
