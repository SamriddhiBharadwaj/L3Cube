import asyncio
import argparse
from pathlib import Path

from translation_pipeline import SQLiteChunkStore, run_preprocessing_pipeline

async def main(input_path: Path, target_language: str, database_path: Path):
    queue = await run_preprocessing_pipeline(
        str(input_path),
        document_id="doc-001",
        max_tokens=512,
        target_language=target_language,
    )

    chunks = []
    while not queue.empty():
        chunk = await queue.get()
        chunks.append(chunk)
        queue.task_done()

    lang = queue.preprocessed.language if hasattr(queue, "preprocessed") and queue.preprocessed else None
    page_headers = queue.preprocessed.page_headers if hasattr(queue, "preprocessed") and queue.preprocessed else []
    total_sentences = sum(len(c.sentences) for c in chunks)

    # Collect document-wide warnings
    doc_warnings = []
    for c in chunks:
        for w in c.warnings:
            doc_warnings.append(f"Chunk {c.unitIndex}: {w}")
    if lang and lang.code_switch_flags:
        for f in lang.code_switch_flags:
            doc_warnings.append(f"Sentence {f.sentence_id}: {f.reason} ({f.detected_language})")

    report_lines = [
        "English Document Preprocessing Report",
        "====================================",
        f"Document ID: {chunks[0].documentId if chunks else 'doc-001'}",
        f"Detected Language: {lang.detected_language if lang else 'unknown'} (confidence: {lang.confidence if lang else 0.0:.2f})",
        f"Target Language: {target_language}",
        f"Chunk count: {len(chunks)}",
        f"Total sentence records: {total_sentences}",
        f"Page headers removed: {len(page_headers)}",
        "",
        "WARNINGS SUMMARY",
        "================",
        "\n".join(f"- {w}" for w in doc_warnings) if doc_warnings else "No warnings flagged.",
        "",
        "Chunk fields are shown separately. Context is neighboring text and is not",
        "part of srcText; its overlap with adjacent chunks is intentional.",
        "",
        "TRANSLATION CHUNKS",
        "==================",
    ]

    for chunk in chunks:
        report_lines.extend(
            [
                "",
                f"Chunk {chunk.unitIndex}",
                f"  Chunk ID: {chunk.chunkId}",
                f"  Section ID: {chunk.sectionId}",
                f"  Paragraph ID: {chunk.paragraphId}",
                f"  Status: {chunk.status}",
                f"  Tokens: {chunk.contentTokenCount} content + {chunk.contextTokenCount} context (budget: 512)",
                f"  Unknown token rate: {chunk.unknownTokenRate:.2%}",
                f"  Warnings: {', '.join(chunk.warnings) or 'none'}",
                f"  Sentence count: {len(chunk.sentences)}",
                "  Preceding context:",
                f"    {chunk.precedingContext or '[none]'}",
                "  Source text (translation input):",
                f"    {chunk.srcText}",
                "  Following context:",
                f"    {chunk.followingContext or '[none]'}",
            ]
        )

    store = SQLiteChunkStore(str(database_path))
    store.initialize()
    saved_count = store.save(queue.preprocessed, chunks)

    output_path = Path(__file__).with_name("pipeline_output.txt")
    output_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks to {output_path} and saved {saved_count} chunks to {database_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess and chunk an English .txt document.")
    parser.add_argument("input_file", type=Path, help="Path to a UTF-8 English .txt document")
    parser.add_argument("--target-language", default="hin_Deva", help="IndicTrans2 target language code")
    parser.add_argument("--database", type=Path, default=Path(__file__).with_name("translation_pipeline.db"), help="SQLite database path")
    args = parser.parse_args()
    asyncio.run(main(args.input_file, args.target_language, args.database))