# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""LangExtract client: wraps the langextract library for entity extraction.

This module is the designated transport boundary for LLM API calls made via
the langextract library. All langextract usage is confined here per ARCH-002.

The client:
    1. Builds few-shot examples covering all four entity types.
    2. Calls ``lx.extract`` via ``asyncio.to_thread`` to keep the handler async.
    3. Normalises raw ``AnnotatedDocument`` output into ``ModelEntityRecord`` instances.
    4. Deduplicates by ``(entity_type, normalised_text)``, keeping first occurrence.

.. versionadded:: 0.7.0
    Initial implementation for entity extraction pipeline.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from omnimemory.models.crawl.model_entities_extracted_event import ModelEntityRecord

__all__ = [
    "ClientLangExtract",
    "LangExtractExtractionError",
    "LangExtractParseError",
    "LangExtractTimeoutError",
]

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LangExtractParseError(Exception):
    """Raised when the langextract result cannot be parsed into ModelEntityRecord list."""


class LangExtractTimeoutError(Exception):
    """Raised when the langextract extraction exceeds the configured timeout."""


class LangExtractExtractionError(Exception):
    """Raised when langextract raises an unexpected runtime error."""


# ---------------------------------------------------------------------------
# Entity type mapping
# ---------------------------------------------------------------------------

_ENTITY_TYPE_MAP: dict[str, str] = {
    "CODE_ENTITY": "code_entity",
    "CONCEPT": "concept",
    "RELATIONSHIP": "relationship",
    "TICKET_REF": "ticket_ref",
}

# ---------------------------------------------------------------------------
# Few-shot examples (built lazily to avoid import-time langextract dependency)
# ---------------------------------------------------------------------------


def _build_few_shot_examples() -> list[object]:
    """Build few-shot ExampleData objects for all four entity types."""
    import langextract.data as lx_data  # io-audit: ignore-next-line net-client

    return [
        lx_data.ExampleData(
            text=(
                "class NodeFilesystemCrawlerEffect:\n"
                "    def execute_effect(self) -> None: ...\n"
                "# See OMN-2733 and PR #99.\n"
                "# concept: document ingestion pipeline"
            ),
            extractions=[
                lx_data.Extraction(
                    extraction_class="CODE_ENTITY",
                    extraction_text="NodeFilesystemCrawlerEffect",
                ),
                lx_data.Extraction(
                    extraction_class="CODE_ENTITY",
                    extraction_text="execute_effect",
                ),
                lx_data.Extraction(
                    extraction_class="TICKET_REF",
                    extraction_text="OMN-2733",
                    attributes={"ticket_id": "OMN-2733"},
                ),
                lx_data.Extraction(
                    extraction_class="TICKET_REF",
                    extraction_text="PR #99",
                    attributes={"ticket_id": "PR-99"},
                ),
                lx_data.Extraction(
                    extraction_class="CONCEPT",
                    extraction_text="document ingestion pipeline",
                ),
                lx_data.Extraction(
                    extraction_class="RELATIONSHIP",
                    extraction_text="NodeFilesystemCrawlerEffect uses execute_effect",
                    attributes={
                        "subject": "NodeFilesystemCrawlerEffect",
                        "relation": "uses",
                        "object": "execute_effect",
                    },
                ),
            ],
        ),
    ]


_EXTRACTION_PROMPT = (
    "Extract all of the following entity types from the provided text:\n"
    "  CODE_ENTITY: Python/TypeScript classes, functions, methods, and variables.\n"
    "  CONCEPT: Key domain concepts, architectural patterns, and technical terms.\n"
    "  RELATIONSHIP: Directional relationships between entities "
    "(format: '<subject> <relation> <object>').\n"
    "  TICKET_REF: References to Linear tickets (OMN-NNNN), GitHub PRs (PR #N), "
    "or git SHAs.\n"
    "For TICKET_REF, normalise the ticket_id attribute to uppercase (e.g. OMN-1234, PR-99).\n"
    "For RELATIONSHIP, include subject/relation/object as attributes.\n"
    "Provide char offsets where possible."
)

# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Strip and collapse internal whitespace for deduplication comparison."""
    return re.sub(r"\s+", " ", text.strip())


def _parse_result(
    raw: object,
) -> list[ModelEntityRecord]:
    """Normalise a langextract result into a deduplicated list of ModelEntityRecord.

    Args:
        raw: The return value of ``lx.extract`` — expected to be
            ``list[lx_data.AnnotatedDocument]``.

    Returns:
        Deduplicated list of :class:`ModelEntityRecord`.

    Raises:
        LangExtractParseError: If ``raw`` is not iterable or has unexpected structure.
    """
    if not hasattr(raw, "__iter__"):
        raise LangExtractParseError(
            f"Expected iterable from lx.extract, got {type(raw).__name__}"
        )

    records: list[ModelEntityRecord] = []
    seen: set[tuple[str, str]] = set()

    for annotated_doc in raw:
        extractions = getattr(annotated_doc, "extractions", None)
        if extractions is None:
            _log.warning("AnnotatedDocument missing 'extractions' attribute; skipping")
            continue

        for ext in extractions:
            raw_class: str = getattr(ext, "extraction_class", "") or ""
            raw_text: str = getattr(ext, "extraction_text", "") or ""

            # Skip empty text
            if not raw_text.strip():
                continue

            # Map entity type; unknown → "concept" with original_label preserved
            mapped_type = _ENTITY_TYPE_MAP.get(raw_class.upper())
            extra_attrs: dict[str, str] = {}
            if mapped_type is None:
                _log.warning(
                    "Unknown entity type %r — mapping to 'concept'",
                    raw_class,
                )
                mapped_type = "concept"
                extra_attrs["original_label"] = raw_class

            # For relationships: skip if subject/relation/object attributes are missing
            raw_attrs: dict[str, object] | None = getattr(ext, "attributes", None)
            attrs: dict[str, str] = {}

            if raw_attrs:
                for k, v in raw_attrs.items():
                    if isinstance(v, str):
                        attrs[k] = v
                    elif isinstance(v, list):
                        attrs[k] = ",".join(str(x) for x in v)

            attrs.update(extra_attrs)

            if mapped_type == "relationship":
                has_subject = bool(attrs.get("subject"))
                has_relation = bool(attrs.get("relation"))
                has_object = bool(attrs.get("object"))
                if not (has_subject and has_relation and has_object):
                    _log.warning(
                        "Skipping relationship extraction %r: missing subject/relation/object attrs",
                        raw_text,
                    )
                    continue

            # Canonicalise ticket_id to uppercase
            if mapped_type == "ticket_ref" and "ticket_id" in attrs:
                attrs["ticket_id"] = attrs["ticket_id"].upper()

            # Deduplicate by (entity_type, normalised_text), keep first
            dedup_key = (mapped_type, _normalize_text(raw_text))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            # Extract char offsets from CharInterval if present
            char_interval = getattr(ext, "char_interval", None)
            start_char: int | None = None
            end_char: int | None = None
            if char_interval is not None:
                start_char = getattr(char_interval, "start_pos", None)
                end_char = getattr(char_interval, "end_pos", None)

            records.append(
                ModelEntityRecord(
                    entity_type=mapped_type,  # type: ignore[arg-type]
                    text=raw_text,
                    start_char=start_char,
                    end_char=end_char,
                    attributes=attrs,
                )
            )

    return records


# ---------------------------------------------------------------------------
# ClientLangExtract
# ---------------------------------------------------------------------------


class ClientLangExtract:
    """Async-capable client wrapping the langextract library.

    Builds the OpenAI-compatible language model provider once at construction
    time and reuses it across ``extract()`` calls. The synchronous
    ``lx.extract`` call is offloaded to a thread pool via
    ``asyncio.to_thread`` to keep the handler coroutine non-blocking.
    """

    def __init__(
        self,
        *,
        model_id: str,
        model_url: str,
        api_key: str = "none",
        extraction_passes: int = 1,
        max_workers: int = 2,
    ) -> None:
        self._model_id = model_id
        self._model_url = model_url
        self._api_key = api_key
        self._extraction_passes = extraction_passes
        self._max_workers = max_workers

    def _build_language_model(self) -> object:
        """Build the OpenAILanguageModel provider (lazy to allow easier testing)."""
        from langextract.data import FormatType  # io-audit: ignore-next-line net-client
        from langextract.providers.openai import (  # io-audit: ignore-next-line net-client
            OpenAILanguageModel,
        )

        base_url = self._model_url.rstrip("/") + "/v1" if self._model_url else None
        return OpenAILanguageModel(
            model_id=self._model_id,
            api_key=self._api_key,
            base_url=base_url,
            format_type=FormatType.YAML,
        )

    async def extract(
        self,
        *,
        text: str,
        timeout_seconds: float,
    ) -> list[ModelEntityRecord]:
        """Extract entities from text using the configured LLM.

        Args:
            text: The document text to extract entities from.
            timeout_seconds: Maximum time to wait for the LLM response.

        Returns:
            Deduplicated list of :class:`ModelEntityRecord`.

        Raises:
            LangExtractTimeoutError: If the extraction exceeds ``timeout_seconds``.
            LangExtractExtractionError: If langextract raises a runtime error.
            LangExtractParseError: If the result cannot be parsed.
        """
        import langextract as lx  # io-audit: ignore-next-line net-client
        import langextract.data as lx_data  # io-audit: ignore-next-line net-client
        from langextract import tokenizer as tk  # io-audit: ignore-next-line net-client

        lm = self._build_language_model()
        tokenizer = tk.RegexTokenizer()
        examples = _build_few_shot_examples()
        doc = lx_data.Document(text=text, document_id="doc-0")

        def _run_sync() -> object:
            return lx.extract(
                text_or_documents=[doc],
                prompt_description=_EXTRACTION_PROMPT,
                examples=examples,
                model=lm,
                show_progress=False,
                tokenizer=tokenizer,
                extraction_passes=self._extraction_passes,
                max_workers=self._max_workers,
            )

        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(_run_sync),
                timeout=timeout_seconds,
            )
        except TimeoutError as exc:
            raise LangExtractTimeoutError(
                f"langextract extraction timed out after {timeout_seconds:.1f}s"
            ) from exc
        except Exception as exc:
            raise LangExtractExtractionError(
                f"langextract extraction failed: {exc}"
            ) from exc

        return _parse_result(raw)
