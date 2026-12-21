"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings for API, storage, embeddings, OCR, and Ollama inference."""

    mock_llm: bool
    ollama_base_url: str
    ollama_model: str
    embedding_model: str
    sqlite_path: Path
    chroma_dir: Path
    documents_dir: Path
    source_register_path: Path
    synthetic_data_dir: Path
    tesseract_cmd: str | None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            mock_llm=_parse_bool(os.getenv("MOCK_LLM"), default=False),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            sqlite_path=Path(
                os.getenv(
                    "SQLITE_PATH",
                    str(PROJECT_ROOT / "data" / "sqlite" / "student_services.db"),
                )
            ),
            chroma_dir=Path(
                os.getenv(
                    "CHROMA_DIR",
                    str(PROJECT_ROOT / "data" / "chroma"),
                )
            ),
            documents_dir=Path(
                os.getenv(
                    "DOCUMENTS_DIR",
                    str(PROJECT_ROOT / "data" / "documents"),
                )
            ),
            source_register_path=Path(
                os.getenv(
                    "SOURCE_REGISTER_PATH",
                    str(PROJECT_ROOT / "data" / "source_register.csv"),
                )
            ),
            synthetic_data_dir=Path(
                os.getenv(
                    "SYNTHETIC_DATA_DIR",
                    str(PROJECT_ROOT / "data" / "synthetic"),
                )
            ),
            tesseract_cmd=os.getenv("TESSERACT_CMD") or None,
        )


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings.from_env()
