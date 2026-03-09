# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Entity record model for the LangExtract entity extraction pipeline."""

from __future__ import annotations

from typing import Literal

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
