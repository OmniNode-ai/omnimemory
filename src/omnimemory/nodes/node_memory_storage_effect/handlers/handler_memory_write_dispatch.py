# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Dispatch handler serving memory-write-requested commands (OMN-26659).

The storage node's contract subscribes to
``onex.cmd.omnimemory.memory-write-requested.v1``. The payload is validated as
``ModelMemoryStorageRequest`` and executed by the injected storage handler; the
response is published on the node's ``memory-stored`` topic. With no storage
handler, no publish callback or a malformed payload the handler raises, so the
message is nacked instead of acknowledged without an outcome.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from omnibase_core.enums.enum_execution_shape import EnumMessageCategory
from omnibase_core.enums.enum_node_kind import EnumNodeKind
from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.models.dispatch.model_dispatch_context import ModelDispatchContext

from omnimemory.nodes.node_memory_storage_effect.models import (
    ModelMemoryStorageRequest,
)
from omnimemory.runtime.contract_topics import canonical_topic_to_dispatch_alias
from omnimemory.runtime.dispatch_handlers import (
    _COMMAND_ENVELOPE_KEYS,
    DispatchReturn,
    _get_dispatch_payload,
    _node_topics,
    _publish_lifecycle_event,
    logger,
)

if TYPE_CHECKING:
    from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

    from omnimemory.nodes.node_memory_storage_effect.adapters.adapter_filesystem import (
        HandlerFileSystemAdapter,
    )

_STORAGE = _node_topics("node_memory_storage_effect")

DISPATCH_ALIAS_MEMORY_WRITE_REQUESTED = canonical_topic_to_dispatch_alias(
    _STORAGE.subscribed("memory-write-requested")
)

PublishCallback = (
    Callable[[str, dict[str, object]], Awaitable[None]]
    | Callable[[str, dict[str, object]], None]
)


def create_memory_write_dispatch_handler(
    *,
    storage_handler: HandlerFileSystemAdapter | None,
    publish_callback: PublishCallback | None,
    correlation_id: UUID | None = None,
) -> Callable[
    [ModelEventEnvelope[object], ModelDispatchContext],
    Awaitable[DispatchReturn],
]:
    """Create the dispatch handler for memory-write-requested commands."""
    stored_topic = _STORAGE.published("memory-stored")

    async def _handle(
        envelope: ModelEventEnvelope[object],
        context: ModelDispatchContext,
    ) -> DispatchReturn:
        ctx_correlation_id = (
            correlation_id or getattr(context, "correlation_id", None) or uuid4()
        )
        if storage_handler is None:
            raise RuntimeError(
                "memory-write-requested refused: no storage handler is wired "
                f"(correlation_id={ctx_correlation_id})"
            )
        if publish_callback is None:
            raise RuntimeError(
                "memory-write-requested outcome cannot be published: no publish "
                f"callback is wired (correlation_id={ctx_correlation_id})"
            )

        payload = _get_dispatch_payload(envelope)
        if not isinstance(payload, dict):
            raise ValueError(
                "memory-write-requested payload must be a JSON object, got "
                f"{type(payload).__name__} (correlation_id={ctx_correlation_id})"
            )
        fields = {k: v for k, v in payload.items() if k not in _COMMAND_ENVELOPE_KEYS}
        # The request model is strict (Python types); a bus payload is JSON.
        request = ModelMemoryStorageRequest.model_validate(fields, strict=False)

        response = await storage_handler.execute(request)
        logger.info(
            "Memory write processed via dispatch engine "
            "(operation=%s, status=%s, correlation_id=%s)",
            request.operation,
            response.status,
            ctx_correlation_id,
        )
        await _publish_lifecycle_event(publish_callback, stored_topic, response)
        return []

    return _handle


def register_memory_write_route(
    engine: MessageDispatchEngine,
    storage_handler: HandlerFileSystemAdapter | None,
    publish_callback: PublishCallback | None,
) -> None:
    """Register the memory-write dispatcher and its route on an open engine."""
    engine.register_dispatcher(
        dispatcher_id="memory-write-handler",
        dispatcher=create_memory_write_dispatch_handler(
            storage_handler=storage_handler, publish_callback=publish_callback
        ),
        category=EnumMessageCategory.COMMAND,
        node_kind=EnumNodeKind.EFFECT,
        message_types=None,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="memory-write-route",
            topic_pattern=DISPATCH_ALIAS_MEMORY_WRITE_REQUESTED,
            message_category=EnumMessageCategory.COMMAND,
            handler_id="memory-write-handler",
            description="Routes memory-write-requested commands to the storage handler.",
        )
    )
