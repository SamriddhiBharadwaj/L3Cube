"""SQLite persistence for preprocessed documents and translation chunks."""

import json
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from .models import PreprocessedDocument, TranslationChunk


class SQLiteChunkStore:
    """Persist document metadata and ordered translation chunks in SQLite."""

    def __init__(self, database_path: str) -> None:
        self.database_path = str(database_path)

    def _connect(self) -> sqlite3.Connection:
        path = Path(self.database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_language TEXT NOT NULL,
                    target_language TEXT NOT NULL,
                    genre TEXT,
                    register TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    section_id TEXT NOT NULL,
                    paragraph_id TEXT NOT NULL,
                    unit_index INTEGER NOT NULL,
                    src_text TEXT NOT NULL,
                    preceding_context TEXT,
                    following_context TEXT,
                    status TEXT NOT NULL,
                    repair_count INTEGER NOT NULL,
                    content_token_count INTEGER NOT NULL,
                    context_token_count INTEGER NOT NULL,
                    unknown_token_rate REAL NOT NULL,
                    warnings_json TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
                    UNIQUE (document_id, unit_index)
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document_order
                    ON chunks(document_id, unit_index);
                """
            )

    def save(
        self,
        preprocessed: PreprocessedDocument,
        chunks: Sequence[TranslationChunk],
    ) -> int:
        document = preprocessed.document
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    document_id, title, source_language, target_language,
                    genre, register, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    title = excluded.title,
                    source_language = excluded.source_language,
                    target_language = excluded.target_language,
                    genre = excluded.genre,
                    register = excluded.register,
                    status = excluded.status,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at
                """,
                (
                    document.documentId,
                    document.title,
                    document.sourceLanguage,
                    document.targetLanguage,
                    document.genre,
                    document.register,
                    document.status,
                    document.createdAt.isoformat(),
                    document.updatedAt.isoformat(),
                ),
            )
            connection.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                (document.documentId,),
            )
            connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, section_id, paragraph_id, unit_index,
                    src_text, preceding_context, following_context, status,
                    repair_count, content_token_count, context_token_count,
                    unknown_token_rate, warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunkId,
                        chunk.documentId,
                        chunk.sectionId,
                        chunk.paragraphId,
                        chunk.unitIndex,
                        chunk.srcText,
                        chunk.precedingContext,
                        chunk.followingContext,
                        chunk.status,
                        chunk.repairCount,
                        chunk.contentTokenCount,
                        chunk.contextTokenCount,
                        chunk.unknownTokenRate,
                        json.dumps(chunk.warnings),
                    )
                    for chunk in sorted(chunks, key=lambda item: item.unitIndex)
                ],
            )
            return len(chunks)

    def list_chunks(self, document_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ?
                ORDER BY unit_index
                """,
                (document_id,),
            ).fetchall()
            return list(rows)
