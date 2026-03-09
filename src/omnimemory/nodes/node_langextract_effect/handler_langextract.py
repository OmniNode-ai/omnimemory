# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""LangExtractEffect handler: extracts structured entities from documents using LangExtract.

Architecture:
    Runs **parallel to KreuzbergParseEffect** as an independent consumer group on
    the same document-discovered and document-changed topics. Where kreuzberg
    extracts raw text, LangExtract extracts typed entities (code entities,
    concepts, relationships, and ticket references) for downstream Memgraph
    graph construction.

    The handler reads the source file directly (text files only — extension
    whitelist is configurable) and calls the LangExtract client.

    Hard limits:
        - Files with unsupported extensions: emit entity-extraction-failed
          with error_code=unsupported_type.
        - Documents > max_doc_chars: emit failed with error_code=too_large.
        - Extraction timeout: emit failed with error_code=timeout.
        - Extraction/parse errors: emit failed with error_code=extraction_error.
        - Paths outside document_root: emit failed with error_code=path_violation.

    Idempotency:
        Cache files live at <cache_dir>/<sha256(source_url)>.json and store a
        full_cache_key = sha256(content_fingerprint + extractor_version +
        model_id + prompt_version). On cache hit, the entities are re-emitted
        as from_cache=True without calling the LLM.

    Document ID:
        Computed as UUID from the first 16 bytes of
        sha256(source_url + content_hash + extractor_version).

Example::

    from omnimemory.nodes.node_langextract_effect.handler_langextract import (
        HandlerLangExtract,
    )
    from omnimemory.nodes.node_langextract_effect.models import ModelLangExtractConfig
    from pathlib import Path

    config = ModelLangExtractConfig(
        model_url="http://192.168.86.200:8101",  # onex-allow-internal-ip
        extractor_version="1.0.0",
        cache_dir=Path("/tmp/langextract_cache"),  # noqa: S108
    )
    handler = HandlerLangExtract(config=config)
    await handler.process_event(event=event, env_prefix="dev", publish_callback=cb)

.. versionadded:: 0.7.0
    Initial implementation for entity extraction pipeline.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from omnimemory.models.crawl.model_entities_extracted_event import (
    ModelEntitiesExtractedEvent,
)
from omnimemory.models.crawl.model_entity_record import ModelEntityRecord
from omnimemory.models.crawl.model_entity_extraction_failed_event import (
    ModelEntityExtractionFailedEvent,
)
from omnimemory.nodes.node_langextract_effect.clients.client_langextract import (
    ClientLangExtract,
    LangExtractExtractionError,
    LangExtractParseError,
    LangExtractTimeoutError,
)

if TYPE_CHECKING:
    from omnimemory.models.crawl.model_document_changed_event import (
        ModelDocumentChangedEvent,
    )
    from omnimemory.models.crawl.model_document_discovered_event import (
        ModelDocumentDiscoveredEvent,
    )
    from omnimemory.nodes.node_langextract_effect.models.model_langextract_config import (
        ModelLangExtractConfig,
    )

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Path helpers (verbatim from handler_kreuzberg_parse.py)
# ---------------------------------------------------------------------------


def _validate_source_path(source_url: str, document_root: Path) -> Path:
    """Validate that source_url resolves to a path within document_root.

    Raises:
        ValueError: If source_url is absolute and outside document_root, or
            contains ``..`` components that would escape document_root.
    """
    candidate = Path(source_url)
    # Resolve relative to document_root so that relative paths are anchored.
    if not candidate.is_absolute():
        resolved = (document_root / candidate).resolve()
    else:
        resolved = candidate.resolve()

    # Ensure the resolved path is within the document root.
    try:
        resolved.relative_to(document_root.resolve())
    except ValueError:
        raise ValueError(
            f"source_url {source_url!r} resolves to {resolved} which is outside "
            f"the permitted document root {document_root.resolve()}"
        )
    return resolved


def _compute_document_id(
    source_url: str,
    content_hash: str,
    extractor_version: str,
) -> UUID:
    """Compute a stable document UUID from source_url, content_hash, and extractor_version.

    Uses the first 16 bytes of sha256(source_url + content_hash + extractor_version)
    formatted as a UUID v4-like identifier.
    """
    raw = (source_url + content_hash + extractor_version).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return uuid.UUID(bytes=digest[:16])


def _source_url_slug(source_url: str) -> str:
    """Compute sha256 hex of source_url for use as a cache filename component."""
    return hashlib.sha256(source_url.encode("utf-8")).hexdigest()


def _compute_full_cache_key(
    content_fingerprint: str,
    extractor_version: str,
    model_id: str,
    prompt_version: str,
) -> str:
    """Compute a cache key that captures all extraction-affecting parameters."""
    raw = (content_fingerprint + extractor_version + model_id + prompt_version).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Idempotency cache (synchronous — called via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _read_cache(
    cache_path: Path,
) -> tuple[str, list[dict[str, object]]] | None:
    """Read idempotency cache entry.

    Returns:
        ``(full_cache_key, entities_list)`` if the file exists and is valid JSON,
        ``None`` otherwise.
    """
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        full_cache_key: str = data["full_cache_key"]
        entities: list[dict[str, object]] = data["entities"]
        return full_cache_key, entities
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None


def _write_cache(
    cache_path: Path,
    full_cache_key: str,
    records: list[ModelEntityRecord],
) -> None:
    """Write idempotency cache entry."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "full_cache_key": full_cache_key,
        "entities": [r.model_dump(mode="json") for r in records],
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


class HandlerLangExtract:
    """Handler that uses LangExtract to extract structured entities from documents.

    This handler is stateless except for the injected configuration and client.
    All I/O is async; filesystem operations run via asyncio.to_thread.
    """

    def __init__(
        self,
        config: ModelLangExtractConfig,
        client: ClientLangExtract | None = None,
    ) -> None:
        self._config = config
        self._client = client or ClientLangExtract(
            model_id=config.model_id,
            model_url=config.model_url,
            api_key=config.api_key,
            extraction_passes=config.extraction_passes,
            max_workers=config.max_workers,
        )

    async def process_event(
        self,
        event: ModelDocumentDiscoveredEvent | ModelDocumentChangedEvent,
        env_prefix: str,
        publish_callback: Callable[[str, dict[str, object]], Coroutine[Any, Any, None]],
    ) -> None:
        """Process a single document discovered or changed event.

        Args:
            event: The triggering document event carrying source_ref and
                content_fingerprint.
            env_prefix: Environment prefix used to build fully-qualified
                topic names (e.g. "dev", "prod").
            publish_callback: Async callable that accepts (topic, payload_dict)
                and publishes the message to the event bus.
        """
        source_url = event.source_ref
        content_hash = event.content_fingerprint
        config = self._config

        extracted_topic = (
            f"{env_prefix}.{config.publish_topic_extracted}"
            if env_prefix
            else config.publish_topic_extracted
        )
        failed_topic = (
            f"{env_prefix}.{config.publish_topic_failed}"
            if env_prefix
            else config.publish_topic_failed
        )
        now = datetime.now(tz=timezone.utc)

        # Validate source path against document_root
        document_root = config.document_root
        if str(document_root) == "/":
            _log.warning(
                "document_root is set to filesystem root ('/'). "
                "Set LANGEXTRACT_DOCUMENT_ROOT to a tighter path in production."
            )
        try:
            validated_path = _validate_source_path(source_url, document_root)
        except ValueError as exc:
            _log.warning(
                "Path violation rejected",
                extra={"source_url": source_url, "error": str(exc)},
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="path_violation",
                error_detail=f"Path violation: {exc}",
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return

        # Check extension whitelist
        extension = validated_path.suffix.lower()
        if extension not in config.supported_extensions:
            _log.debug(
                "Unsupported extension skipped",
                extra={"source_url": source_url, "extension": extension},
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="unsupported_type",
                error_detail=(
                    f"File extension {extension!r} is not in supported_extensions "
                    f"{config.supported_extensions}"
                ),
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return

        # Read source file
        try:
            text: str = await asyncio.to_thread(
                validated_path.read_text, "utf-8", "replace"
            )
        except OSError as exc:
            _log.warning(
                "Failed to read source file",
                extra={"source_url": source_url, "error": str(exc)},
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="extraction_error",
                error_detail=f"Failed to read source file: {exc}",
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return

        # Check document size
        if len(text) > config.max_doc_chars:
            _log.warning(
                "Document too large for entity extraction",
                extra={
                    "source_url": source_url,
                    "char_count": len(text),
                    "max_doc_chars": config.max_doc_chars,
                },
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="too_large",
                error_detail=(
                    f"Document size {len(text)} chars exceeds "
                    f"max_doc_chars={config.max_doc_chars}"
                ),
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return

        # Check idempotency cache
        slug = _source_url_slug(source_url)
        cache_path = config.cache_dir / f"{slug}.json"
        full_cache_key = _compute_full_cache_key(
            content_hash,
            config.extractor_version,
            config.model_id,
            config.prompt_version,
        )

        cached = await asyncio.to_thread(_read_cache, cache_path)
        if cached is not None:
            stored_key, stored_entities = cached
            if stored_key == full_cache_key:
                _log.debug(
                    "Idempotent cache hit — re-emitting entities without re-extracting",
                    extra={"source_url": source_url},
                )
                records = [ModelEntityRecord(**e) for e in stored_entities]
                document_id = _compute_document_id(
                    source_url, content_hash, config.extractor_version
                )
                extracted_event = ModelEntitiesExtractedEvent(
                    correlation_id=event.correlation_id,
                    emitted_at_utc=now,
                    document_id=document_id,
                    source_url=source_url,
                    content_hash=content_hash,
                    entity_count=len(records),
                    entities=tuple(records),
                    extractor_version=config.extractor_version,
                    model_id=config.model_id,
                    from_cache=True,
                )
                await publish_callback(extracted_topic, extracted_event.model_dump(mode="json"))
                return

        # Run extraction
        try:
            records = await self._client.extract(
                text=text,
                timeout_seconds=config.timeout_seconds,
            )
        except LangExtractTimeoutError:
            _log.warning(
                "LangExtract extraction timed out",
                extra={"source_url": source_url, "timeout_seconds": config.timeout_seconds},
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="timeout",
                error_detail=(
                    f"LangExtract extraction timed out after {config.timeout_seconds}s"
                ),
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return
        except (LangExtractExtractionError, LangExtractParseError) as exc:
            _log.warning(
                "LangExtract extraction error",
                extra={"source_url": source_url, "error": str(exc)},
            )
            failed_event = ModelEntityExtractionFailedEvent(
                correlation_id=event.correlation_id,
                emitted_at_utc=now,
                source_url=source_url,
                content_hash=content_hash,
                error_code="extraction_error",
                error_detail=str(exc),
                extractor_version=config.extractor_version,
            )
            await publish_callback(failed_topic, failed_event.model_dump(mode="json"))
            return

        # Write idempotency cache
        try:
            await asyncio.to_thread(_write_cache, cache_path, full_cache_key, records)
        except OSError as exc:
            _log.warning(
                "Failed to write entity extraction cache",
                extra={
                    "source_url": source_url,
                    "cache_path": str(cache_path),
                    "error": str(exc),
                },
            )
            # Cache write failure is non-fatal; extraction succeeded.

        # Compute document_id and emit success event
        document_id = _compute_document_id(
            source_url, content_hash, config.extractor_version
        )
        extracted_event = ModelEntitiesExtractedEvent(
            correlation_id=event.correlation_id,
            emitted_at_utc=now,
            document_id=document_id,
            source_url=source_url,
            content_hash=content_hash,
            entity_count=len(records),
            entities=tuple(records),
            extractor_version=config.extractor_version,
            model_id=config.model_id,
            from_cache=False,
        )
        await publish_callback(extracted_topic, extracted_event.model_dump(mode="json"))
        _log.info(
            "LangExtract entity extraction complete",
            extra={
                "source_url": source_url,
                "document_id": str(document_id),
                "entity_count": len(records),
            },
        )
