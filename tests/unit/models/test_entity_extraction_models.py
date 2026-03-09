# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Unit tests for entity extraction event models.

Tests cover:
    - ModelEntityRecord: construction, validation, immutability
    - ModelEntitiesExtractedEvent: construction, field constraints
    - ModelEntityExtractionFailedEvent: construction, error_code enum

Usage:
    pytest tests/unit/models/test_entity_extraction_models.py -m unit -v
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from omnimemory.models.crawl.model_entities_extracted_event import (
    ModelEntitiesExtractedEvent,
    ModelEntityRecord,
)
from omnimemory.models.crawl.model_entity_extraction_failed_event import (
    ModelEntityExtractionFailedEvent,
)

_FAKE_HASH = "a" * 64
_NOW = datetime.now(tz=timezone.utc)


# ---------------------------------------------------------------------------
# ModelEntityRecord
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelEntityRecord:
    def test_code_entity_construction(self) -> None:
        rec = ModelEntityRecord(
            entity_type="code_entity",
            text="HandlerKreuzbergParse",
            start_char=0,
            end_char=21,
        )
        assert rec.entity_type == "code_entity"
        assert rec.text == "HandlerKreuzbergParse"
        assert rec.start_char == 0
        assert rec.end_char == 21
        assert rec.attributes == {}

    def test_concept_with_attributes(self) -> None:
        rec = ModelEntityRecord(
            entity_type="concept",
            text="document ingestion",
            attributes={"original_label": "INGESTION_CONCEPT"},
        )
        assert rec.attributes["original_label"] == "INGESTION_CONCEPT"

    def test_ticket_ref_no_offsets(self) -> None:
        rec = ModelEntityRecord(entity_type="ticket_ref", text="OMN-1234")
        assert rec.start_char is None
        assert rec.end_char is None

    def test_relationship_entity(self) -> None:
        rec = ModelEntityRecord(entity_type="relationship", text="uses -> HandlerKreuzbergParse")
        assert rec.entity_type == "relationship"

    def test_empty_text_rejected(self) -> None:
        with pytest.raises(Exception):
            ModelEntityRecord(entity_type="concept", text="")

    def test_frozen_model(self) -> None:
        rec = ModelEntityRecord(entity_type="concept", text="parsing")
        with pytest.raises(Exception):
            rec.text = "mutated"  # type: ignore[misc]

    def test_extra_fields_rejected(self) -> None:
        with pytest.raises(Exception):
            ModelEntityRecord(entity_type="concept", text="parsing", unknown_field="x")  # type: ignore[call-arg]

    def test_invalid_entity_type_rejected(self) -> None:
        with pytest.raises(Exception):
            ModelEntityRecord(entity_type="unknown_type", text="something")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# ModelEntitiesExtractedEvent
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelEntitiesExtractedEvent:
    def _make_event(self, **overrides: object) -> ModelEntitiesExtractedEvent:
        defaults: dict[str, object] = {
            "correlation_id": uuid4(),
            "emitted_at_utc": _NOW,
            "document_id": uuid4(),
            "source_url": "/repo/src/handler.py",
            "content_hash": _FAKE_HASH,
            "entity_count": 2,
            "entities": (
                ModelEntityRecord(entity_type="code_entity", text="HandlerKreuzbergParse"),
                ModelEntityRecord(entity_type="ticket_ref", text="OMN-1234"),
            ),
            "extractor_version": "1.0.0",
            "model_id": "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",
        }
        defaults.update(overrides)
        return ModelEntitiesExtractedEvent(**defaults)  # type: ignore[arg-type]

    def test_basic_construction(self) -> None:
        event = self._make_event()
        assert event.event_type == "EntitiesExtracted"
        assert event.schema_version == "v1"
        assert event.from_cache is False
        assert len(event.entities) == 2

    def test_from_cache_true(self) -> None:
        event = self._make_event(from_cache=True)
        assert event.from_cache is True

    def test_empty_entities_allowed(self) -> None:
        event = self._make_event(entity_count=0, entities=())
        assert event.entity_count == 0
        assert event.entities == ()

    def test_invalid_content_hash_rejected(self) -> None:
        with pytest.raises(Exception):
            self._make_event(content_hash="not_a_hash")

    def test_frozen_event(self) -> None:
        event = self._make_event()
        with pytest.raises(Exception):
            event.entity_count = 99  # type: ignore[misc]

    def test_event_id_auto_generated(self) -> None:
        event1 = self._make_event()
        event2 = self._make_event()
        assert event1.event_id != event2.event_id


# ---------------------------------------------------------------------------
# ModelEntityExtractionFailedEvent
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelEntityExtractionFailedEvent:
    def _make_failed_event(self, **overrides: object) -> ModelEntityExtractionFailedEvent:
        defaults: dict[str, object] = {
            "correlation_id": uuid4(),
            "emitted_at_utc": _NOW,
            "source_url": "/repo/src/handler.py",
            "content_hash": _FAKE_HASH,
            "error_code": "extraction_error",
            "error_detail": "LLM returned malformed output",
            "extractor_version": "1.0.0",
        }
        defaults.update(overrides)
        return ModelEntityExtractionFailedEvent(**defaults)  # type: ignore[arg-type]

    def test_all_error_codes(self) -> None:
        for code in ("unsupported_type", "too_large", "timeout", "extraction_error", "path_violation"):
            event = self._make_failed_event(error_code=code)
            assert event.error_code == code

    def test_invalid_error_code_rejected(self) -> None:
        with pytest.raises(Exception):
            self._make_failed_event(error_code="unknown_code")

    def test_basic_construction(self) -> None:
        event = self._make_failed_event()
        assert event.event_type == "EntityExtractionFailed"
        assert event.schema_version == "v1"

    def test_frozen_event(self) -> None:
        event = self._make_failed_event()
        with pytest.raises(Exception):
            event.error_detail = "mutated"  # type: ignore[misc]

    def test_invalid_content_hash_rejected(self) -> None:
        with pytest.raises(Exception):
            self._make_failed_event(content_hash="short")
