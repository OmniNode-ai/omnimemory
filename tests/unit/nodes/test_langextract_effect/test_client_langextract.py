# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Unit tests for ClientLangExtract normalisation and error handling.

All tests mock the langextract library and asyncio.to_thread so that no
real LLM calls are made. Tests cover:
    - CODE_ENTITY → "code_entity" mapping
    - Deduplication by (entity_type, normalised_text)
    - Relationship without attrs is skipped
    - ticket_id canonicalisation to uppercase
    - Unknown entity type → "concept" with original_label
    - Timeout raises LangExtractTimeoutError
    - LangExtract runtime error raises LangExtractExtractionError

Usage:
    pytest tests/unit/nodes/test_langextract_effect/ -m unit -v
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omnimemory.nodes.node_langextract_effect.clients.client_langextract import (
    ClientLangExtract,
    LangExtractExtractionError,
    LangExtractParseError,
    LangExtractTimeoutError,
    _parse_result,
)

# ---------------------------------------------------------------------------
# Fake data structures mirroring langextract.data types
# ---------------------------------------------------------------------------


@dataclass
class FakeCharInterval:
    start_pos: int | None = None
    end_pos: int | None = None


@dataclass
class FakeExtraction:
    extraction_class: str
    extraction_text: str
    char_interval: FakeCharInterval | None = None
    attributes: dict[str, Any] | None = None


@dataclass
class FakeAnnotatedDocument:
    extractions: list[FakeExtraction] = field(default_factory=list)


# ---------------------------------------------------------------------------
# _parse_result unit tests (pure logic, no mocking needed)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestParseResult:
    def test_code_entity_mapped_correctly(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction("CODE_ENTITY", "HandlerKreuzbergParse"),
                ]
            )
        ]
        records = _parse_result(raw)
        assert len(records) == 1
        assert records[0].entity_type == "code_entity"
        assert records[0].text == "HandlerKreuzbergParse"

    def test_all_entity_types_mapped(self) -> None:
        exts = [
            FakeExtraction("CODE_ENTITY", "my_func"),
            FakeExtraction("CONCEPT", "document ingestion"),
            FakeExtraction(
                "RELATIONSHIP",
                "A uses B",
                attributes={"subject": "A", "relation": "uses", "object": "B"},
            ),
            FakeExtraction(
                "TICKET_REF",
                "OMN-1234",
                attributes={"ticket_id": "omn-1234"},
            ),
        ]
        raw = [FakeAnnotatedDocument(extractions=exts)]
        records = _parse_result(raw)
        types = {r.entity_type for r in records}
        assert types == {"code_entity", "concept", "relationship", "ticket_ref"}

    def test_deduplication_keeps_first(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction("CONCEPT", "parsing"),
                    FakeExtraction("CONCEPT", "parsing"),  # duplicate
                    FakeExtraction("CONCEPT", "  parsing  "),  # normalised duplicate
                ]
            )
        ]
        records = _parse_result(raw)
        assert len(records) == 1
        assert records[0].text == "parsing"

    def test_relationship_without_attrs_skipped(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction("RELATIONSHIP", "A uses B"),  # no attrs
                ]
            )
        ]
        records = _parse_result(raw)
        assert records == []

    def test_relationship_partial_attrs_skipped(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction(
                        "RELATIONSHIP",
                        "A uses B",
                        attributes={"subject": "A", "relation": "uses"},
                        # missing "object"
                    ),
                ]
            )
        ]
        records = _parse_result(raw)
        assert records == []

    def test_ticket_id_canonicalised_to_uppercase(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction(
                        "TICKET_REF",
                        "omn-1234",
                        attributes={"ticket_id": "omn-1234"},
                    ),
                ]
            )
        ]
        records = _parse_result(raw)
        assert len(records) == 1
        assert records[0].attributes["ticket_id"] == "OMN-1234"

    def test_unknown_entity_type_mapped_to_concept(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction("UNKNOWN_TYPE", "some entity"),
                ]
            )
        ]
        records = _parse_result(raw)
        assert len(records) == 1
        assert records[0].entity_type == "concept"
        assert records[0].attributes["original_label"] == "UNKNOWN_TYPE"

    def test_empty_text_skipped(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction("CONCEPT", ""),
                    FakeExtraction("CONCEPT", "   "),
                ]
            )
        ]
        records = _parse_result(raw)
        assert records == []

    def test_char_offsets_preserved(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[
                    FakeExtraction(
                        "CODE_ENTITY",
                        "HandlerKreuzbergParse",
                        char_interval=FakeCharInterval(start_pos=6, end_pos=27),
                    ),
                ]
            )
        ]
        records = _parse_result(raw)
        assert records[0].start_char == 6
        assert records[0].end_char == 27

    def test_non_iterable_raises_parse_error(self) -> None:
        with pytest.raises(LangExtractParseError):
            _parse_result(42)  # type: ignore[arg-type]

    def test_empty_input_returns_empty(self) -> None:
        records = _parse_result([FakeAnnotatedDocument(extractions=[])])
        assert records == []

    def test_multiple_documents_merged(self) -> None:
        raw = [
            FakeAnnotatedDocument(
                extractions=[FakeExtraction("CODE_ENTITY", "func_a")]
            ),
            FakeAnnotatedDocument(
                extractions=[FakeExtraction("CODE_ENTITY", "func_b")]
            ),
        ]
        records = _parse_result(raw)
        texts = {r.text for r in records}
        assert texts == {"func_a", "func_b"}


# ---------------------------------------------------------------------------
# ClientLangExtract async tests (mock asyncio.to_thread)
# ---------------------------------------------------------------------------

_CLIENT_MOD = "omnimemory.nodes.node_langextract_effect.clients.client_langextract"


def _make_client() -> ClientLangExtract:
    return ClientLangExtract(
        model_id="test-model",
        model_url="http://localhost:8000",
        api_key="none",
        extraction_passes=1,
        max_workers=1,
    )


def _make_raw_result(extractions: list[FakeExtraction]) -> list[FakeAnnotatedDocument]:
    return [FakeAnnotatedDocument(extractions=extractions)]


@pytest.mark.unit
class TestClientLangExtract:
    async def test_successful_extraction(self) -> None:
        client = _make_client()
        raw = _make_raw_result(
            [
                FakeExtraction("CODE_ENTITY", "MyClass"),
                FakeExtraction("TICKET_REF", "OMN-999", attributes={"ticket_id": "OMN-999"}),
            ]
        )
        with (
            patch(f"{_CLIENT_MOD}.asyncio.to_thread", new=AsyncMock(return_value=raw)),
            patch(f"{_CLIENT_MOD}.asyncio.wait_for", new=AsyncMock(return_value=raw)),
            patch.object(client, "_build_language_model", return_value=MagicMock()),
        ):
            records = await client.extract(text="class MyClass: pass", timeout_seconds=60.0)

        assert any(r.entity_type == "code_entity" and r.text == "MyClass" for r in records)

    async def test_timeout_raises_langextract_timeout_error(self) -> None:
        client = _make_client()
        with (
            patch(
                f"{_CLIENT_MOD}.asyncio.wait_for",
                new=AsyncMock(side_effect=TimeoutError()),
            ),
            patch.object(client, "_build_language_model", return_value=MagicMock()),
        ):
            with pytest.raises(LangExtractTimeoutError):
                await client.extract(text="some text", timeout_seconds=5.0)

    async def test_runtime_error_raises_extraction_error(self) -> None:
        client = _make_client()
        with (
            patch(
                f"{_CLIENT_MOD}.asyncio.wait_for",
                new=AsyncMock(side_effect=RuntimeError("LLM failure")),
            ),
            patch.object(client, "_build_language_model", return_value=MagicMock()),
        ):
            with pytest.raises(LangExtractExtractionError):
                await client.extract(text="some text", timeout_seconds=60.0)

    async def test_empty_document_returns_empty_list(self) -> None:
        client = _make_client()
        raw = _make_raw_result([])
        with (
            patch(f"{_CLIENT_MOD}.asyncio.wait_for", new=AsyncMock(return_value=raw)),
            patch.object(client, "_build_language_model", return_value=MagicMock()),
        ):
            records = await client.extract(text="", timeout_seconds=60.0)
        assert records == []
