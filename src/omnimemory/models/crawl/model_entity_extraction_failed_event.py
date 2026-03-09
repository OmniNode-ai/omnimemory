# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Entity extraction failure event model for the LangExtract pipeline."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class ModelEntityExtractionFailedEvent(BaseModel):
    """Emitted when LangExtract fails to extract entities from a document.

    Published to: {env}.onex.evt.omnimemory.entity-extraction-failed.v1

    Error codes:
        unsupported_type: File extension not in the supported whitelist.
        too_large: Document exceeds max_doc_chars limit.
        timeout: LLM extraction request timed out.
        extraction_error: LLM returned malformed output or client error.
        path_violation: source_url resolves outside permitted document_root.

    All fields are frozen; this event is immutable after construction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: UUID = Field(
        default_factory=uuid4,
        description="Unique identifier for this event instance",
    )
    event_type: Literal["EntityExtractionFailed"] = Field(
        default="EntityExtractionFailed",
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
    source_url: str = Field(
        description="Absolute path or URL identifying the source document",
    )
    content_hash: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 hex digest of the raw document content",
    )
    error_code: Literal[
        "unsupported_type",
        "too_large",
        "timeout",
        "extraction_error",
        "path_violation",
    ] = Field(description="Machine-readable error category")
    error_detail: str = Field(description="Human-readable error description")
    extractor_version: str = Field(
        min_length=1,
        description="Semver string identifying the extractor version",
    )
