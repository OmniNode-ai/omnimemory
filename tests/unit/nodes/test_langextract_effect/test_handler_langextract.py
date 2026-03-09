# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Unit tests for HandlerLangExtract.

Tests cover:
    - Unsupported extension emits entity-extraction-failed(unsupported_type)
    - Idempotent cache hit emits from_cache=True
    - Cache miss on extractor_version change triggers re-extraction
    - Cache miss on prompt_version change triggers re-extraction
    - Document too large emits entity-extraction-failed(too_large)
    - Successful extraction emits entities-extracted
    - Path traversal emits entity-extraction-failed(path_violation)
    - OSError reading file emits entity-extraction-failed(extraction_error)
    - Timeout emits entity-extraction-failed(timeout)
    - Extraction error emits entity-extraction-failed(extraction_error)

All tests mock filesystem I/O and the LangExtract client.

Usage:
    pytest tests/unit/nodes/test_langextract_effect/ -m unit -v
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from omnimemory.models.crawl.model_document_discovered_event import (
    ModelDocumentDiscoveredEvent,
)
from omnimemory.models.crawl.model_entities_extracted_event import ModelEntityRecord
from omnimemory.nodes.node_langextract_effect.clients.client_langextract import (
    LangExtractExtractionError,
    LangExtractTimeoutError,
)
from omnimemory.nodes.node_langextract_effect.handler_langextract import (
    HandlerLangExtract,
    _compute_full_cache_key,
    _write_cache,
)
from omnimemory.nodes.node_langextract_effect.models.model_langextract_config import (
    ModelLangExtractConfig,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FAKE_FINGERPRINT = "a" * 64
_FAKE_CONTENT_BLOB_REF = "sha256:" + "a" * 64
_HANDLER_MOD = "omnimemory.nodes.node_langextract_effect.handler_langextract"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_discovered_event(
    source_ref: str,
    content_fingerprint: str = _FAKE_FINGERPRINT,
) -> ModelDocumentDiscoveredEvent:
    from omnimemory.enums.crawl.enum_context_source_type import EnumContextSourceType
    from omnimemory.enums.crawl.enum_crawler_type import EnumCrawlerType
    from omnimemory.enums.crawl.enum_detected_doc_type import EnumDetectedDocType

    return ModelDocumentDiscoveredEvent(
        correlation_id=uuid4(),
        emitted_at_utc=datetime.now(tz=timezone.utc),
        crawler_type=EnumCrawlerType.FILESYSTEM,
        crawl_scope="omninode/omnimemory",
        trigger_source="scheduled",
        source_ref=source_ref,
        source_type=EnumContextSourceType.REPO_DERIVED,
        source_version=None,
        content_fingerprint=content_fingerprint,
        content_blob_ref=_FAKE_CONTENT_BLOB_REF,
        token_estimate=100,
        scope_ref="omninode/omnimemory",
        detected_doc_type=EnumDetectedDocType.UNKNOWN_MD,
        tags=[],
        priority_hint=50,
    )


def _make_config(
    tmp_dir: Path,
    extractor_version: str = "1.0.0",
    prompt_version: str = "v1",
    max_doc_chars: int = 500_000,
) -> ModelLangExtractConfig:
    return ModelLangExtractConfig(
        model_id="test-model",
        model_url="http://localhost:8000",
        api_key="none",
        document_root=tmp_dir,
        extractor_version=extractor_version,
        prompt_version=prompt_version,
        max_doc_chars=max_doc_chars,
        cache_dir=tmp_dir / "cache",
        supported_extensions=(".py", ".md", ".txt"),
    )


def _make_mock_client(records: list[ModelEntityRecord] | None = None) -> MagicMock:
    client = MagicMock()
    client.extract = AsyncMock(return_value=records or [])
    return client


async def _collect_published(
    handler: HandlerLangExtract,
    event: ModelDocumentDiscoveredEvent,
) -> list[tuple[str, dict[str, Any]]]:
    published: list[tuple[str, dict[str, Any]]] = []

    async def _cb(topic: str, payload: dict[str, Any]) -> None:
        published.append((topic, payload))

    await handler.process_event(event=event, env_prefix="test", publish_callback=_cb)
    return published


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHandlerLangExtract:
    async def test_unsupported_extension_emits_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "doc.pdf"
            src.write_text("pdf content")

            config = _make_config(tmp)
            handler = HandlerLangExtract(config=config, client=_make_mock_client())
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "unsupported_type"
        assert ".pdf" in payload["error_detail"]

    async def test_idempotent_cache_hit_emits_from_cache_true(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            config = _make_config(tmp)
            records = [ModelEntityRecord(entity_type="code_entity", text="MyHandler")]

            # Pre-populate cache
            cache_dir = tmp / "cache"
            cache_dir.mkdir()
            import hashlib

            slug = hashlib.sha256(str(src).encode()).hexdigest()
            cache_path = cache_dir / f"{slug}.json"
            full_key = _compute_full_cache_key(
                _FAKE_FINGERPRINT, "1.0.0", "test-model", "v1"
            )
            _write_cache(cache_path, full_key, records)

            handler = HandlerLangExtract(config=config, client=_make_mock_client())
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entities-extracted" in topic
        assert payload["from_cache"] is True
        handler._client.extract.assert_not_called()  # type: ignore[attr-defined]

    async def test_cache_miss_on_extractor_version_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            config = _make_config(tmp, extractor_version="2.0.0")
            records_v2 = [ModelEntityRecord(entity_type="code_entity", text="MyHandler")]

            # Pre-populate cache with OLD version
            cache_dir = tmp / "cache"
            cache_dir.mkdir()
            import hashlib

            slug = hashlib.sha256(str(src).encode()).hexdigest()
            cache_path = cache_dir / f"{slug}.json"
            old_key = _compute_full_cache_key(
                _FAKE_FINGERPRINT, "1.0.0", "test-model", "v1"
            )
            _write_cache(cache_path, old_key, records_v2)

            mock_client = _make_mock_client(records_v2)
            handler = HandlerLangExtract(config=config, client=mock_client)
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entities-extracted" in topic
        assert payload["from_cache"] is False
        mock_client.extract.assert_called_once()

    async def test_cache_miss_on_prompt_version_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            config = _make_config(tmp, prompt_version="v2")
            records = [ModelEntityRecord(entity_type="concept", text="handler")]

            # Pre-populate cache with v1 prompt
            cache_dir = tmp / "cache"
            cache_dir.mkdir()
            import hashlib

            slug = hashlib.sha256(str(src).encode()).hexdigest()
            cache_path = cache_dir / f"{slug}.json"
            old_key = _compute_full_cache_key(
                _FAKE_FINGERPRINT, "1.0.0", "test-model", "v1"
            )
            _write_cache(cache_path, old_key, records)

            mock_client = _make_mock_client(records)
            handler = HandlerLangExtract(config=config, client=mock_client)
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert payload["from_cache"] is False
        mock_client.extract.assert_called_once()

    async def test_too_large_doc_emits_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "bigfile.py"
            src.write_text("x" * 1000)

            config = _make_config(tmp, max_doc_chars=500)
            handler = HandlerLangExtract(config=config, client=_make_mock_client())
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "too_large"

    async def test_successful_extraction_emits_entities(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            records = [
                ModelEntityRecord(entity_type="code_entity", text="MyHandler"),
                ModelEntityRecord(entity_type="ticket_ref", text="OMN-999"),
            ]
            mock_client = _make_mock_client(records)
            config = _make_config(tmp)
            handler = HandlerLangExtract(config=config, client=mock_client)
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entities-extracted" in topic
        assert payload["from_cache"] is False
        assert payload["entity_count"] == 2
        assert len(payload["entities"]) == 2

    async def test_path_traversal_emits_path_violation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Create a subfolder as document_root to make traversal detectable
            doc_root = tmp / "docs"
            doc_root.mkdir()

            config = _make_config(doc_root)
            handler = HandlerLangExtract(config=config, client=_make_mock_client())
            # Attempt traversal to parent
            event = _make_discovered_event("../outside.py")

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "path_violation"

    async def test_oserror_reading_file_emits_extraction_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Point to a file that doesn't exist
            src = tmp / "missing.py"

            config = _make_config(tmp)
            handler = HandlerLangExtract(config=config, client=_make_mock_client())
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "extraction_error"
        assert "Failed to read source file" in payload["error_detail"]

    async def test_timeout_emits_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            mock_client = _make_mock_client()
            mock_client.extract = AsyncMock(
                side_effect=LangExtractTimeoutError("timed out")
            )
            config = _make_config(tmp)
            handler = HandlerLangExtract(config=config, client=mock_client)
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "timeout"

    async def test_extraction_error_emits_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            mock_client = _make_mock_client()
            mock_client.extract = AsyncMock(
                side_effect=LangExtractExtractionError("LLM error")
            )
            config = _make_config(tmp)
            handler = HandlerLangExtract(config=config, client=mock_client)
            event = _make_discovered_event(str(src))

            published = await _collect_published(handler, event)

        assert len(published) == 1
        topic, payload = published[0]
        assert "entity-extraction-failed" in topic
        assert payload["error_code"] == "extraction_error"

    async def test_document_id_is_stable(self) -> None:
        """Same inputs produce same document_id across two calls."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "handler.py"
            src.write_text("class MyHandler: pass")

            records = [ModelEntityRecord(entity_type="code_entity", text="MyHandler")]
            config = _make_config(tmp)

            handler1 = HandlerLangExtract(config=config, client=_make_mock_client(records))
            handler2 = HandlerLangExtract(config=config, client=_make_mock_client(records))

            published1 = await _collect_published(handler1, _make_discovered_event(str(src)))
            published2 = await _collect_published(handler2, _make_discovered_event(str(src)))

        # Second call hits cache — both should have same document_id
        doc_id1 = published1[0][1]["document_id"]
        doc_id2 = published2[0][1]["document_id"]
        assert doc_id1 == doc_id2
