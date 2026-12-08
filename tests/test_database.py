"""Tests for SQLite document and chunk persistence."""

import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from translation_pipeline.database import SQLiteChunkStore
from translation_pipeline.models import (
    DocumentRecord,
    LanguageDetection,
    PreprocessedDocument,
    TranslationChunk,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        now = datetime.now(timezone.utc)
        self.document = DocumentRecord(
            documentId="doc-db",
            title="sample",
            sourceLanguage="eng_Latn",
            targetLanguage="hin_Deva",
            genre=None,
            register=None,
            status="preprocessed",
            createdAt=now,
            updatedAt=now,
        )
        self.preprocessed = PreprocessedDocument(
            document=self.document,
            normalized_text="First sentence. Second sentence.",
            paragraphs=[],
            language=LanguageDetection("en", 1.0, True),
            char_count=30,
            line_count=1,
        )

    def _chunks(self) -> list[TranslationChunk]:
        return [
            TranslationChunk(
                chunkId=f"chunk-{index}",
                documentId="doc-db",
                sectionId="doc-db:section-0001",
                paragraphId="doc-db:paragraph-0001",
                unitIndex=index,
                srcText=text,
                precedingContext=None,
                followingContext=None,
                status="pending",
                warnings=["test warning"] if index == 0 else [],
            )
            for index, text in enumerate(("First sentence.", "Second sentence."))
        ]

    def test_save_persists_document_and_ordered_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "nested" / "translation.db"
            store = SQLiteChunkStore(str(database_path))
            store.initialize()

            saved = store.save(self.preprocessed, self._chunks())

            self.assertEqual(saved, 2)
            rows = store.list_chunks("doc-db")
            self.assertEqual([row["unit_index"] for row in rows], [0, 1])
            self.assertEqual(rows[0]["src_text"], "First sentence.")

            with sqlite3.connect(database_path) as connection:
                document_count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            self.assertEqual(document_count, 1)

    def test_save_replaces_existing_chunks_for_document(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = SQLiteChunkStore(str(Path(directory) / "translation.db"))
            store.initialize()

            store.save(self.preprocessed, self._chunks())
            replacement = [
                TranslationChunk(
                    chunkId="chunk-replacement",
                    documentId="doc-db",
                    sectionId="doc-db:section-0001",
                    paragraphId="doc-db:paragraph-0001",
                    unitIndex=0,
                    srcText="Replacement.",
                    precedingContext=None,
                    followingContext=None,
                )
            ]
            store.save(self.preprocessed, replacement)

            rows = store.list_chunks("doc-db")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["chunk_id"], "chunk-replacement")


if __name__ == "__main__":
    unittest.main()
