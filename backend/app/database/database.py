"""SQLAlchemy database engine, session factory, and health check utilities."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

Base = declarative_base()


def _normalize_url(database_url: str) -> str:
    url = str(database_url or "").strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


class DatabaseManager:
    """Encapsulates SQLAlchemy engine (SQLite or PostgreSQL) and session lifecycle."""

    def __init__(self, database_url: str) -> None:
        self.database_url = _normalize_url(database_url)
        self.backend_name = "postgresql" if self.database_url.startswith("postgresql") else "sqlite"

        kwargs: dict = {"pool_pre_ping": True}
        if self.backend_name == "sqlite":
            kwargs["connect_args"] = {"check_same_thread": False}
            if self.database_url == "sqlite:///:memory:":
                kwargs["poolclass"] = StaticPool
        else:
            kwargs["pool_size"] = 5
            kwargs["max_overflow"] = 5
            kwargs["pool_recycle"] = 1800

        self.engine: Engine = create_engine(self.database_url, **kwargs)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

    def init_db(self) -> None:
        from . import models  # noqa: F401

        Base.metadata.create_all(bind=self.engine)
        self._ensure_additive_columns()

    def _ensure_additive_columns(self) -> None:
        """Non-destructively add new optional columns to existing legacy SQLite tables."""
        inspector = inspect(self.engine)
        if not inspector.has_table("prediction_history"):
            return
        existing = {col["name"] for col in inspector.get_columns("prediction_history")}
        additions = [
            ("storage_backend", "VARCHAR(32)"),
            ("heatmap_object_key", "VARCHAR(512)"),
            ("overlay_object_key", "VARCHAR(512)"),
        ]
        missing = [(col, col_type) for col, col_type in additions if col not in existing]
        if not missing:
            return
        with self.engine.begin() as conn:
            for col, col_type in missing:
                conn.execute(text(f"ALTER TABLE prediction_history ADD COLUMN {col} {col_type}"))

    def check_health(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def get_session(self) -> Generator[Session, None, None]:
        db = self.SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def dispose(self) -> None:
        self.engine.dispose()
