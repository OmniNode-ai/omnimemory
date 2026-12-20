# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""A memory write command reaches the storage handler through the bus (OMN-26659).

The storage node declares ``onex.cmd.omnimemory.memory-write-requested.v1`` in
its contract. Every test drives the runtime's own entry point: a raw bus
message goes through ``create_dispatch_callback`` into the engine built by
``create_memory_dispatch_engine``. The storage handler is the real filesystem
adapter on a temporary directory; no store is mocked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from omnibase_core.enums.enum_subject_type import EnumSubjectType
from omnibase_core.models.omnimemory import (
    ModelCostLedger,
    ModelMemorySnapshot,
    ModelSubjectRef,
)
from omnibase_core.models.primitives.model_semver import ModelSemVer

from omnimemory.models.config.model_node_event_bus_topics import (
    ModelNodeEventBusTopics,
)
from omnimemory.nodes.node_memory_storage_effect import (
    HandlerFileSystemAdapter,
    ModelFileSystemAdapterConfig,
    ModelMemoryStorageRequest,
)
from omnimemory.nodes.node_memory_storage_effect.handlers.handler_memory_write_dispatch import (
    DISPATCH_ALIAS_MEMORY_WRITE_REQUESTED,
)
from omnimemory.runtime.contract_topics import (
    collect_subscribe_topics_from_contracts,
)
from omnimemory.runtime.dispatch_handlers import (
    create_dispatch_callback,
    create_memory_dispatch_engine,
)

WRITE_TOPIC = "onex.cmd.omnimemory.memory-write-requested.v1"
STORED_TOPIC = "onex.evt.omnimemory.memory-stored.v1"


@dataclass
class _BusMessage:
    value: bytes
    acked: bool = False
    nacked: bool = False

    async def ack(self) -> None:
        self.acked = True

    async def nack(self) -> None:
        self.nacked = True


@dataclass
class _Published:
    events: list[tuple[str, dict[str, object]]] = field(default_factory=list)

    async def __call__(self, topic: str, value: dict[str, object]) -> None:
        self.events.append((topic, value))

    def on(self, topic: str) -> list[dict[str, object]]:
        return [value for t, value in self.events if t == topic]


def _snapshot() -> ModelMemorySnapshot:
    return ModelMemorySnapshot(
        snapshot_id=uuid4(),
        subject=ModelSubjectRef(subject_type=EnumSubjectType.AGENT, subject_id=uuid4()),
        cost_ledger=ModelCostLedger(budget_total=100.0),
        schema_version=ModelSemVer(major=1, minor=0, patch=0),
    )


def _write_message(snapshot: ModelMemorySnapshot) -> _BusMessage:
    request = ModelMemoryStorageRequest(operation="store", snapshot=snapshot)
    return _BusMessage(value=json.dumps(request.model_dump(mode="json")).encode())


async def _deliver(
    message: _BusMessage,
    *,
    published: _Published,
    storage_handler: HandlerFileSystemAdapter | None,
) -> None:
    engine = create_memory_dispatch_engine(
        intent_consumer=MagicMock(),
        intent_query_handler=MagicMock(),
        publish_callback=published,
        storage_handler=storage_handler,
    )
    callback = create_dispatch_callback(
        engine=engine, dispatch_topic=DISPATCH_ALIAS_MEMORY_WRITE_REQUESTED
    )
    await callback(message)


@pytest.mark.unit
class TestStorageContractDeclaresWriteTopic:
    def test_contract_subscribes_to_the_write_command_topic(self) -> None:
        storage = ModelNodeEventBusTopics.from_node_contract(
            "omnimemory.nodes.node_memory_storage_effect"
        )
        assert storage.subscribed("memory-write-requested") == WRITE_TOPIC

    def test_runtime_subscribes_to_the_write_command_topic(self) -> None:
        assert WRITE_TOPIC in collect_subscribe_topics_from_contracts()


@pytest.mark.unit
class TestWriteCommandReachesStorageHandler:
    @pytest.mark.asyncio
    async def test_store_command_persists_and_publishes_memory_stored(
        self, tmp_path: Path
    ) -> None:
        adapter = HandlerFileSystemAdapter(
            ModelFileSystemAdapterConfig(base_path=tmp_path)
        )
        snapshot = _snapshot()
        published = _Published()
        message = _write_message(snapshot)

        await _deliver(message, published=published, storage_handler=adapter)

        stored = published.on(STORED_TOPIC)
        assert len(stored) == 1
        assert stored[0]["status"] == "success"
        assert message.acked
        assert not message.nacked
        read_back = await adapter.execute(
            ModelMemoryStorageRequest(
                operation="retrieve", snapshot_id=str(snapshot.snapshot_id)
            )
        )
        assert read_back.status == "success"
        assert read_back.snapshot is not None
        assert read_back.snapshot.snapshot_id == snapshot.snapshot_id

    @pytest.mark.asyncio
    async def test_no_storage_handler_nacks_and_publishes_nothing(self) -> None:
        published = _Published()
        message = _write_message(_snapshot())

        await _deliver(message, published=published, storage_handler=None)

        assert published.events == []
        assert message.nacked
        assert not message.acked
