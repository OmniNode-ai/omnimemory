# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An unset embedding endpoint is refused by name (OMN-20936)."""

from __future__ import annotations

import pytest

from omnimemory.models.config.model_navigation_client_settings import (
    ModelNavigationClientSettings,
)
from omnimemory.nodes.node_navigation_history_reducer.handlers.handler_navigation_history_reducer import (
    HandlerNavigationHistoryWriter,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_embed_without_endpoint_names_the_missing_setting() -> None:
    writer = HandlerNavigationHistoryWriter(
        pg_dsn="postgresql://db.example.test/x",
        embedding_url="",
        settings=ModelNavigationClientSettings(
            embedding_model="test-embedding",
            pg_command_timeout_seconds=1.0,
            qdrant_timeout_seconds=1,
            embedding_http_timeout_seconds=1.0,
        ),
    )

    with pytest.raises(ValueError) as refused:
        await writer._embed_text("goal")

    message = str(refused.value)
    assert "LLM_EMBEDDING_URL" in message
    assert "ONEX_SKILL_OVERLAY_ROOTS" in message
