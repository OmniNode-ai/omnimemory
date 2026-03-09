# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Entity extraction output event models for the LangExtract pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class ModelEntityRecord(BaseModel):
    """A single extracted entity from a document.

    Represents one unit of structured information identified by the
    LangExtract node — a code entity, concept, relationship, or ticket
    reference.

    All fields are frozen; this record is immutable after construction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_type: Literal["code_entity", "concept", "relationship", "ticket_ref"]
    text: str = Field(min_length=1)
    start_char: int | None = None
    end_char: int | None = None
    attributes: dict[str, str] = Field(default_factory=dict)


class ModelEntitiesExtractedEvent(BaseModel):
    """Emitted when LangExtract successfully extracts entities from a document.

    Published to: {env}.onex.evt.omnimemory.entities-extracted.v1

    All fields are frozen; this event is immutable after construction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this event instance",
    )
    event_type: Literal["EntitiesExtracted"] = Field(
        default="EntitiesExtracted",
        description="Discriminator for event routing and deserialization",
    )
    schema_version: Literal["v1"] = Field(
        default="v1",
        description="Schema version for forward-compatibility",
    )
    correlation_id: UUID = Field(
        ...,
        description="Correlation ID threaded from the originating document event",
    )
    emitted_at_utc: datetime = Field(
        ...,
        description="ISO-8601 UTC timestamp when this event was emitted",
    )
    document_id: UUID = Field(
        ...,
        description="Stable document UUID computed from source_url + content_hash + extractor_version",
    )
    source_url: str = Field(
        min_length=1,
        description="Absolute path or URL identifying the source document",
    )
    content_hash: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 hex digest of the raw document content",
    )
    entity_count: int = Field(
        ge=0,
        description="Total number of entities extracted (convenience count)",
    )
    entities: tuple[ModelEntityRecord, ...] = Field(
        description="Tuple of extracted entity records",
    )
    extractor_version: str = Field(
        min_length=1,
        description="Semver string identifying the extractor version (e.g. '1.0.0')",
    )
    model_id: str = Field(
        min_length=1,
        description="LLM model ID used for extraction (e.g. 'mlx-community/DeepSeek-R1-...')",
    )
    from_cache: bool = Field(
        default=False,
        description="True if this event was re-emitted from idempotency cache without re-extracting",
    )
