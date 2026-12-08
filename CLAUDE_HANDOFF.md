# Claude Handoff: L3Cube Translation Pipeline

## Purpose


The project originally began as Hindi-source preprocessing. The user later corrected the source-language requirement to English. `legal-3.txt` is the English sample; `legal-3__hindi.txt` is legacy input and should not be passed to the current English pipeline.

## Repository Map

- `translation_pipeline/models.py` — shared dataclasses for document, paragraph, sentence, language result, preprocessed document, and chunk records.
- `translation_pipeline/preprocessing.py` — UTF-8 loading, Unicode/whitespace normalization, English paragraph and sentence splitting, and language detection.
- `translation_pipeline/chunking.py` — IndicTrans2 tokenization, context budget reservation, sentence-safe chunk construction, overlap fields, and relational-shape chunk records.
- `translation_pipeline/pipeline.py` — async orchestration and an ordered `asyncio.Queue`.
- `translation_pipeline/database.py` — SQLite persistence for documents and ordered translation chunks.
- `translation_pipeline/__init__.py` — public API exports.
- `tests/test_pipeline.py` — deterministic tests using injected extractor outputs and a fake tokenizer.
- `requirements.txt` — runtime libraries and Transformers compatibility range.
- `pyproject.toml` — package metadata and Python >=3.11 requirement.
- `REPO_OVERVIEW.md` — an earlier architecture overview; it may not reflect all recent model changes. Treat this handoff as the more current implementation-status summary.

## Runtime Flow

1. `tester.py` parses `input_file` and `--target-language` (default `hin_Deva`).
2. `run_preprocessing_pipeline(...)` calls synchronous preprocessing and chunking in worker threads with `asyncio.to_thread`.
3. `TextLoader` requires a `.txt` suffix and strict UTF-8 decoding.
4. `Normalizer` applies NFC, line-ending and whitespace cleanup, punctuation normalization, and control-character removal.
5. `ParagraphSplitter` creates paragraph and section IDs, recognizing simple English headings such as Chapter, Section, Part, Appendix, Introduction, Conclusion, and Summary.
6. `SentenceSplitter` splits at English `.`, `!`, and `?` followed by whitespace.
7. English language detection runs against the split sentences.
9. `IndicTrans2Tokenizer` prefixes `eng_Latn` and the chosen target code for token counting. `TokenBudgetManager` reserves 12% of `max_tokens` for overlap. The chunker groups full sentences, prefers paragraph boundaries, and raises if one sentence itself exceeds the content budget.
10. `OverlapInjector` stores preceding and following context in separate fields; it does not append context to `srcText`.
11. `ChunkBuilder` assigns UUIDs, sequential zero-based `unitIndex`, `status="pending"`, and `repairCount=0`.
12. `TranslationChunkQueue` is pre-populated in `unitIndex` order.
13. `tester.py` optionally persists the document and chunks to SQLite with `--database`.

## Data Contracts

`DocumentRecord` has `documentId`, title, `sourceLanguage="eng_Latn"`, target language, genre, register, status, and timestamps.


`TranslationChunk` has `chunkId`, document/section/paragraph IDs, `unitIndex`, `srcText`, separate `precedingContext` and `followingContext`, `status`, and `repairCount`.

## Current Model Choices and Constraints

- **IndicTrans2 tokenizer:** current code points to `ai4bharat/indictrans2-en-indic-1B` and encodes source as `eng_Latn` plus target language. Earlier requests returned 403; the user later said access is available, but a successful English-checkpoint tokenizer load has not yet been verified. The tokenizer is all chunking needs; the pipeline does not load IndicTrans2 translation weights or translate text.
- **Transformers:** `requirements.txt` pins `transformers>=4.51,<5`; Transformers 5.x broke the remote IndicTrans2 config by removing `transformers.onnx`.
- **Privacy:** the source examples are legal documents. Any proposed hosted LLM review must be checked against data/privacy constraints; a local model or an explicit opt-in may be preferable.



The user approved proceeding with that approach, but the follow-up request switched to documenting the repository. **No LLM client, prompt, reviewer stage, configuration, or tests have been added yet.** Treat this as an outstanding next feature, not an existing capability.


CLI:

```bash
.venv312/bin/python tester.py legal-3.txt
.venv312/bin/python tester.py legal-3.txt --target-language hin_Deva
```


## Verification Snapshot

Most recent verified test baseline from the workspace:

```bash
.venv312/bin/python tester.py --help
.venv312/bin/python -m unittest discover -s tests -v
```

Observed: CLI help showed the positional `input_file` and optional target flag; **19 unit tests passed**. `git status --short --ignored` showed `.DS_Store`, both virtual environments, `pipeline_output.txt`, and Python `__pycache__` directories ignored. `origin` is configured as `https://github.com/SamriddhiBharadwaj/L3Cube.git`.


## Recommended Next Steps

6. Keep actual translation, consistency repair, persistence, and final assembly out of scope until separately specified.
