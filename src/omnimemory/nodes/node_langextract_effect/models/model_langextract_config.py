# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""Handler configuration model for LangExtractEffect node."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelLangExtractConfig(  # omnimemory-model-exempt: handler config
    BaseModel
):
    """Configuration for HandlerLangExtract.

    All values may be sourced from environment variables (prefixed
    LANGEXTRACT_) or injected directly. Frozen to prevent accidental
    mutation after construction.

    The model_id should be the exact model identifier as reported by the
    vLLM /v1/models endpoint (e.g. 'mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit').
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    model_id: str = Field(
        default="mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",
        description=(
            "Exact model identifier as served by the vLLM endpoint "
            "(LANGEXTRACT_MODEL_ID)"
        ),
    )
    model_url: str = Field(
        default="",
        description=(
            "Base URL of the vLLM OpenAI-compatible API endpoint, "
            "e.g. 'http://192.168.86.200:8101'. "  # onex-allow-internal-ip
            "The /v1 path is appended automatically (LANGEXTRACT_MODEL_URL)."
        ),
    )
    api_key: str = Field(
        default="none",
        description="API key for the LLM service (usually 'none' for local vLLM) (LANGEXTRACT_API_KEY)",
    )
    document_root: Path = Field(
        default=Path("/"),
        description=(
            "Root directory that source_ref paths must be confined to. "
            "Defaults to filesystem root (permissive). "
            "Set to a tighter path in production (LANGEXTRACT_DOCUMENT_ROOT)."
        ),
    )
    extractor_version: str = Field(
        ...,
        description="Semver string identifying the extractor version (e.g. '1.0.0') (LANGEXTRACT_EXTRACTOR_VERSION)",
    )
    prompt_version: str = Field(
        default="v1",
        description="Version string for the extraction prompt template (LANGEXTRACT_PROMPT_VERSION)",
    )
    max_doc_chars: int = Field(
        default=500_000,
        ge=1,
        description=(
            "Maximum document size in characters before emitting too_large failure "
            "(default 500k chars ≈ 125k tokens) (LANGEXTRACT_MAX_DOC_CHARS)"
        ),
    )
    timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        description="LLM extraction request timeout in seconds (default 120s) (LANGEXTRACT_TIMEOUT_SECONDS)",
    )
    extraction_passes: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Number of sequential extraction passes for higher recall (LANGEXTRACT_EXTRACTION_PASSES)",
    )
    max_workers: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Maximum parallel LLM API calls within a single extraction (LANGEXTRACT_MAX_WORKERS)",
    )
    supported_extensions: tuple[str, ...] = Field(
        default=(".md", ".py", ".ts", ".yaml", ".yml", ".txt", ".json"),
        description=(
            "Tuple of lowercase file extensions eligible for entity extraction "
            "(LANGEXTRACT_SUPPORTED_EXTENSIONS)"
        ),
    )
    cache_dir: Path = Field(
        default=Path("/tmp/langextract_cache"),  # noqa: S108
        description="Directory for idempotency cache JSON files (LANGEXTRACT_CACHE_DIR)",
    )
    publish_topic_extracted: str = Field(
        default="onex.evt.omnimemory.entities-extracted.v1",
        description="Topic to publish ModelEntitiesExtractedEvent messages to",
    )
    publish_topic_failed: str = Field(
        default="onex.evt.omnimemory.entity-extraction-failed.v1",
        description="Topic to publish ModelEntityExtractionFailedEvent messages to",
    )

    @field_validator("document_root")
    @classmethod
    def _root_must_exist(cls, v: Path) -> Path:
        if not v.is_dir():
            raise ValueError(f"document_root {v!r} is not a directory")
        return v
