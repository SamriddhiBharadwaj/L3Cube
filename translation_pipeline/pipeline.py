"""Async orchestration for one-time preprocessing and sequential chunk handoff."""

import asyncio
import logging
from typing import List, Optional

from .chunking import TextTokenizer, chunk_document
from .models import PreprocessedDocument, TranslationChunk
from .preprocessing import LanguageExtractor, preprocess_document

logger = logging.getLogger(__name__)


class TranslationChunkQueue(asyncio.Queue):
    """An asyncio queue carrying ordered translation chunks."""

    def __init__(
        self,
        chunks: List[TranslationChunk],
        preprocessed: Optional[PreprocessedDocument] = None,
    ) -> None:
        super().__init__()
        self.preprocessed = preprocessed
        for chunk in sorted(chunks, key=lambda item: item.unitIndex):
            self.put_nowait(chunk)


async def run_preprocessing_pipeline(
    file_path: str,
    document_id: str,
    max_tokens: int,
    target_language: str = "hin_Deva",
    genre: Optional[str] = None,
    register: Optional[str] = None,
    tokenizer: Optional[TextTokenizer] = None,
    language_detector: Optional[LanguageExtractor] = None,
) -> TranslationChunkQueue:
    """Run English preprocessing once and return its ordered translation chunks.

    Consumers should use ``await queue.get()`` and call ``queue.task_done()`` after
    each chunk, in the order established by ``unitIndex``.
    """
    preprocessed = await asyncio.to_thread(
        preprocess_document,
        file_path,
        document_id,
        target_language,
        genre,
        register,
        language_detector,
    )
    chunks = await asyncio.to_thread(chunk_document, preprocessed, max_tokens, tokenizer)
    queue = TranslationChunkQueue(chunks, preprocessed=preprocessed)
    logger.info(
        "Pipeline handoff ready: %d chunks for document %s",
        queue.qsize(),
        document_id,
    )
    return queue