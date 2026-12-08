"""English text preprocessing and language detection."""

import logging
import re
import unicodedata
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .models import (
    CodeSwitchFlag,
    DocumentRecord,
    LanguageDetection,
    LoadedText,
    Paragraph,
    PageHeader,
    PreprocessedDocument,
    Sentence,
)

logger = logging.getLogger(__name__)


class TextLoader:
    """Read one UTF-8 plain-text source and capture its raw size metadata."""

    def load(self, file_path: str) -> LoadedText:
        """Decode strictly so corrupt or differently encoded input is not mangled."""
        path = Path(file_path)
        if path.suffix.lower() != ".txt":
            raise ValueError("Only UTF-8 .txt source files are supported")

        raw_text = path.read_bytes().decode("utf-8", errors="strict")
        line_count = raw_text.count("\n") + (1 if raw_text else 0)
        return LoadedText(raw_text, len(raw_text), line_count)


class Normalizer:
    """Normalize extracted English text and recover layout cues from PDF text."""

    _punctuation_map = str.maketrans(
        {
            "“": '"',
            "”": '"',
            "„": '"',
            "‟": '"',
            "‘": "'",
            "’": "'",
            "‚": "'",
            "‛": "'",
            "‐": "-",
            "‑": "-",
            "‒": "-",
            "–": "-",
            "—": "-",
            "…": "...",
            "｡": ".",
            "，": ",",
            "？": "?",
            "！": "!",
            "：": ":",
            "；": ";",
        }
    )
    _page_header = re.compile(
        r"CM\s*\(\s*M\s*\)\s*47/2022\s*&\s*CM\s*\(\s*M\s*\)\s*211/2022"
        r"\s*Page\s+(\d+)\s+of\s+(\d+)",
        re.IGNORECASE,
    )
    _line_enumerator = re.compile(
        r"^(?:\d{1,2}\.|\([ivxlcdm]+\)|\([a-z]\)|[ivxlcdm]+\.|\b[a-z]\.)\s+",
        re.IGNORECASE,
    )

    def normalize(self, text: str) -> str:
        """Return normalized text, while preserving meaningful legal list boundaries."""
        return self.normalize_with_metadata(text)[0]

    def normalize_with_metadata(self, text: str) -> Tuple[str, List[PageHeader]]:
        """Repair PDF extraction artifacts and retain removed page labels as metadata."""
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Repair letter + "s / ‟s / ”s -> 's
        text = re.sub(r'([A-Za-z])["‟”\']s\b', r"\1's", text)
        text = text.translate(self._punctuation_map)
        text = re.sub(r'([A-Za-z])"s\b', r"\1's", text)
        text = re.sub(r"\b(Mr|Mrs|Ms|Miss|Dr|Sh|Smt)\.(?=[A-Za-z])", r"\1. ", text)
        text = re.sub(r"\bwell-\s+reasoned\b", "well-reasoned", text, flags=re.IGNORECASE)

        safe_characters = []
        for character in text:
            if character in ("\n", "\t"):
                safe_characters.append(character)
            elif unicodedata.category(character) == "Cc":
                continue
            else:
                safe_characters.append(character)

        cleaned = "".join(safe_characters)

        # Extract and remove multiline page headers cleanly so no blank line is left mid-sentence
        multiline_header = re.compile(
            r"^[ \t]*(.*?)\bPage\s+(\d+)\s+of\s+(\d+)[ \t]*(?:\n|\Z)",
            re.MULTILINE | re.IGNORECASE,
        )
        page_headers = [
            PageHeader(int(match.group(2)), int(match.group(3)), match.group(0).strip())
            for match in multiline_header.finditer(cleaned)
        ]
        cleaned = multiline_header.sub("", cleaned)

        # Flat header pattern for single-line PDF input
        flat_header = re.compile(
            r"(?:CM\s*\(\s*M\s*\)\s*\d+/\d+\s*(?:&|,|\band\b)?\s*)*\s*Page\s+(\d+)\s+of\s+(\d+)",
            re.IGNORECASE,
        )
        if not page_headers:
            for match in flat_header.finditer(cleaned):
                page_headers.append(
                    PageHeader(int(match.group(1)), int(match.group(2)), match.group(0).strip())
                )
        cleaned = flat_header.sub(" ", cleaned)

        # Structure recovery fallback if input has no newlines
        if cleaned.count("\n") < 3:
            cleaned = re.sub(
                r'(?<=[.!?"])\s+(?=(?:\d{1,2}\.|\([ivxlcdm]+\)|\([a-z]\)|[ivxlcdm]+\.|\b[a-z]\.)\s+[A-Za-z])',
                "\n\n",
                cleaned,
            )

        normalized_parts: List[str] = []
        for line in cleaned.split("\n"):
            if not line.strip():
                if normalized_parts and normalized_parts[-1] != "\n\n":
                    normalized_parts.append("\n\n")
                continue

            is_indented_paragraph = bool(line[:1].isspace())
            stripped = re.sub(r"\s+", " ", line).strip()
            is_enumerator = bool(self._line_enumerator.match(stripped))
            if normalized_parts:
                if normalized_parts[-1] == "\n\n":
                    pass
                elif is_indented_paragraph or is_enumerator:
                    normalized_parts.append("\n\n")
                else:
                    normalized_parts.append(" ")
            normalized_parts.append(stripped)

        normalized_text = "".join(normalized_parts).strip()
        normalized_text = re.sub(r"[ \t]+\n", "\n", normalized_text)
        return normalized_text, page_headers


class ParagraphSplitter:
    """Create paragraph records and lightweight section IDs from text layout."""

    _heading_prefix = re.compile(
        r"^(?:#{1,6}\s+|chapter\b|section\b|part\b|appendix\b|"
        r"introduction\b|conclusion\b|summary\b)",
        re.IGNORECASE,
    )

    def split(self, text: str, document_id: str) -> List[Paragraph]:
        """Split blank-line and recovered-enumerator boundaries with source offsets."""
        section_index = 0
        expected_item_num = 1
        paragraphs: List[Paragraph] = []
        blocks = re.finditer(r"\S.*?(?=\n\s*\n|\Z)", text, flags=re.DOTALL)
        for paragraph_index, match in enumerate(blocks, start=1):
            paragraph_text = match.group()
            is_heading = bool(self._heading_prefix.match(paragraph_text))
            enumerator_match = Normalizer._line_enumerator.match(paragraph_text)
            top_level_num_match = re.match(r"^(\d{1,2})\.\s+", paragraph_text)
            if is_heading:
                section_index += 1
            elif top_level_num_match:
                item_num = int(top_level_num_match.group(1))
                if item_num == expected_item_num or (section_index == 0 and item_num == 1):
                    section_index += 1
                    expected_item_num = item_num + 1
                elif item_num > expected_item_num + 3:
                    # Cited block numbering (e.g. 33., 34. inside section 9)
                    pass
                else:
                    section_index += 1
                    expected_item_num = item_num + 1
            section_id = "{}:section-{:04d}".format(document_id, max(1, section_index))
            paragraphs.append(
                Paragraph(
                    paragraph_id="{}:paragraph-{:04d}".format(document_id, paragraph_index),
                    section_id=section_id,
                    text=paragraph_text,
                    paragraph_index=paragraph_index,
                    is_heading=is_heading,
                    char_start=match.start(),
                    char_end=match.end(),
                    enumerator=enumerator_match.group().strip() if enumerator_match else None,
                )
            )
        return paragraphs


class SentenceSplitter:
    """Split English text while retaining abbreviation, list, and source-offset data."""

    _abbreviations = re.compile(
        r"\b(?:a\.m\.|p\.m\.|mr\.|mrs\.|ms\.|dr\.|sh\.|smt\.|adv\.|hon\.|no\.|nos\.|vs\.|v\.|"
        r"vol\.|sec\.|art\.|para\.|e\.g\.|i\.e\.|etc\.|u\.s\.|u\.k\.|del\.|ltd\.|pvt\.|co\.|corp\.)",
        re.IGNORECASE,
    )
    _enumerator = re.compile(
        r"^\s*(\d{1,2}\.|\([ivxlcdm]+\)|\([a-z]\)|[ivxlcdm]+\.|\b[a-z]\.)\s+",
        re.IGNORECASE,
    )
    _bare_enumerator = re.compile(
        r"^\s*(?:\d{1,2}\.|\([ivxlcdm]+\)|\([a-z]\)|[ivxlcdm]+\.|\b[a-z]\.)\s*$",
        re.IGNORECASE,
    )

    def split(self, paragraphs: Sequence[Paragraph]) -> List[Paragraph]:
        """Split at sentence punctuation, never at decimal/abbreviation or list markers."""
        for paragraph in paragraphs:
            sentence_ranges = self._split_ranges(paragraph.text)
            sentences = []
            for index, (start, end) in enumerate(sentence_ranges, start=1):
                sentence_text = paragraph.text[start:end]
                enumerator_match = self._enumerator.match(sentence_text)
                sentences.append(
                    Sentence(
                        sentence_id="{}:sentence-{:04d}".format(paragraph.paragraph_id, index),
                        text=sentence_text,
                        paragraph_id=paragraph.paragraph_id,
                        section_id=paragraph.section_id,
                        sentence_index=index,
                        char_start=paragraph.char_start + start,
                        char_end=paragraph.char_start + end,
                        enumerator=enumerator_match.group(1) if enumerator_match else None,
                    )
                )
            paragraph.sentences = self._attach_stranded_enumerators(sentences)

        # Cross-paragraph check: if a paragraph ends with a bare enumerator, attach to next paragraph's first sentence
        for p_idx in range(len(paragraphs) - 1):
            curr_p = paragraphs[p_idx]
            next_p = paragraphs[p_idx + 1]
            if curr_p.sentences and self._bare_enumerator.match(curr_p.sentences[-1].text):
                bare = curr_p.sentences.pop()
                if next_p.sentences:
                    first = next_p.sentences[0]
                    first.text = bare.text.strip() + " " + first.text.lstrip()
                    first.char_start = bare.char_start
                    first.enumerator = bare.text.strip()
                else:
                    next_p.sentences.append(bare)

        return list(paragraphs)

    def _split_ranges(self, text: str) -> List[Tuple[int, int]]:
        protected_periods = {
            position
            for match in self._abbreviations.finditer(text)
            for position in range(match.start(), match.end())
            if text[position] == "."
        }
        boundaries = []
        start = 0
        index = 0
        while index < len(text):
            character = text[index]
            if character not in ".!?":
                index += 1
                continue
            numeric_marker = re.match(r"^\s*(\d{1,2}\.)\s+", text[start:])
            is_enumerator_period = bool(
                numeric_marker
                and index == start + numeric_marker.start(1) + len(numeric_marker.group(1)) - 1
            )
            if character == "." and (
                index in protected_periods
                or (index > 0 and index + 1 < len(text) and text[index - 1].isdigit() and text[index + 1].isdigit())
                or is_enumerator_period
            ):
                index += 1
                continue

            end = index + 1
            while end < len(text) and text[end] in '"\'”’)]}':
                end += 1
            next_start = end
            while next_start < len(text) and text[next_start].isspace():
                next_start += 1
            if next_start == end:
                index += 1
                continue
            if self._enumerator.match(text[next_start:]):
                boundaries.append((start, end))
                start = next_start
                index = next_start
                continue
            next_letter = re.search(r"[A-Za-z]", text[next_start:])
            if next_letter and text[next_start + next_letter.start()].islower():
                index += 1
                continue
            boundaries.append((start, end))
            start = next_start
            index = next_start

        if start < len(text):
            boundaries.append((start, len(text)))
        return [(start, end) for start, end in boundaries if text[start:end].strip()]

    @classmethod
    def _attach_stranded_enumerators(cls, sentences: List[Sentence]) -> List[Sentence]:
        """Join a marker-only fragment to its following sentence if malformed input creates one."""
        result = []
        index = 0
        while index < len(sentences):
            sentence = sentences[index]
            if cls._bare_enumerator.match(sentence.text) and index + 1 < len(sentences):
                following = sentences[index + 1]
                marker = sentence.text.strip()
                following.text = marker + " " + following.text.lstrip()
                following.char_start = sentence.char_start
                following.enumerator = marker
                index += 1
            else:
                result.append(sentence)
            index += 1
        for sentence_index, sentence in enumerate(result, start=1):
            sentence.sentence_index = sentence_index
            sentence.sentence_id = "{}:sentence-{:04d}".format(sentence.paragraph_id, sentence_index)
        return result


class LanguageDetector:
    """Confirm English source text and flag sentences containing non-Latin scripts."""

    confidence_threshold = 0.80
    _english_word = re.compile(r"\b[A-Za-z][A-Za-z0-9+#.-]*\b")

    def detect(self, sentences: Sequence[Sentence]) -> LanguageDetection:
        """Use langdetect when installed, with a Unicode Latin-script fallback."""
        full_text = " ".join(sentence.text for sentence in sentences)
        language, confidence = self._detect_one(full_text)
        flags = []
        for sentence in sentences:
            sentence_language, sentence_confidence = self._detect_one(sentence.text)
            has_english = bool(self._english_word.search(sentence.text))
            has_non_latin = self._contains_non_latin_letters(sentence.text)
            if has_english and has_non_latin:
                reason = "mixed_latin_and_non_latin_script"
                flagged_language = "mixed"
            elif sentence_confidence < self.confidence_threshold or sentence_language != "en":
                reason = "low_language_confidence_or_non_english_segment"
                flagged_language = sentence_language
            else:
                continue
            flags.append(
                CodeSwitchFlag(
                    sentence_id=sentence.sentence_id,
                    text=sentence.text,
                    detected_language=flagged_language,
                    confidence=sentence_confidence,
                    reason=reason,
                )
            )
        return LanguageDetection(
            detected_language=language,
            confidence=confidence,
            is_english=(language == "en"),
            code_switch_flags=flags,
        )

    def _detect_one(self, text: str) -> Tuple[str, float]:
        if not text.strip():
            return "unknown", 0.0
        try:
            from langdetect import detect_langs

            results = detect_langs(text)
            if results:
                return results[0].lang, float(results[0].prob)
        except (ImportError, Exception) as error:
            logger.debug("langdetect unavailable or inconclusive: %s", error)

        letters = [character for character in text if character.isalpha()]
        latin_count = sum("LATIN" in unicodedata.name(character, "") for character in letters)
        if letters and latin_count / float(len(letters)) >= 0.7:
            return "en", 0.99
        if letters:
            return "unknown", 0.0
        return "unknown", 0.0

    @staticmethod
    def _contains_non_latin_letters(text: str) -> bool:
        return any(
            character.isalpha() and "LATIN" not in unicodedata.name(character, "")
            for character in text
        )


LanguageExtractor = Callable[[Sequence[Sentence]], LanguageDetection]


def preprocess_document(
    file_path: str,
    document_id: str,
    target_language: str = "hin_Deva",
    genre: Optional[str] = None,
    register: Optional[str] = None,
    language_detector: Optional[LanguageExtractor] = None,
) -> PreprocessedDocument:
    """Run one-time English document processing and language detection."""
    started = perf_counter()
    loaded = TextLoader().load(file_path)
    logger.info("TextLoader completed: %d chars, %d lines", loaded.char_count, loaded.line_count)

    stage_started = perf_counter()
    normalized_text, page_headers = Normalizer().normalize_with_metadata(loaded.raw_text)
    logger.info("Normalizer completed in %.3fs", perf_counter() - stage_started)

    stage_started = perf_counter()
    paragraphs = ParagraphSplitter().split(normalized_text, document_id)
    paragraphs = SentenceSplitter().split(paragraphs)
    sentences = [sentence for paragraph in paragraphs for sentence in paragraph.sentences]
    logger.info(
        "Paragraph and sentence splitting completed in %.3fs: %d paragraphs, %d sentences",
        perf_counter() - stage_started,
        len(paragraphs),
        len(sentences),
    )

    language_fn = language_detector or LanguageDetector().detect
    stage_started = perf_counter()
    language = language_fn(sentences)
    if not language.is_english:
        raise ValueError(
            "Expected an English source document, but detected {!r} "
            "(confidence {:.2f})".format(language.detected_language, language.confidence)
        )
    logger.info(
        "Language detection completed in %.3fs: %d code-switch flags",
        perf_counter() - stage_started,
        len(language.code_switch_flags),
    )

    now = datetime.now(timezone.utc)
    document = DocumentRecord(
        documentId=document_id,
        title=Path(file_path).stem,
        sourceLanguage="eng_Latn",
        targetLanguage=target_language,
        genre=genre,
        register=register,
        status="preprocessed",
        createdAt=now,
        updatedAt=now,
    )
    result = PreprocessedDocument(
        document=document,
        normalized_text=normalized_text,
        paragraphs=paragraphs,
        language=language,
        char_count=loaded.char_count,
        line_count=loaded.line_count,
        page_headers=page_headers,
    )
    logger.info("Preprocessing completed in %.3fs", perf_counter() - started)
    return result