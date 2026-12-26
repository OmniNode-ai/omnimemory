# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Compute handlers read time only from the clock they are given."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from omnimemory.models.persona import ModelPersonaSignal
from omnimemory.nodes.node_persona_builder_compute.handlers import (
    HandlerPersonaClassify,
)
from omnimemory.nodes.node_semantic_analyzer_compute.handlers.handler_semantic_compute import (
    HandlerSemanticCompute,
)

pytestmark = pytest.mark.unit


def test_persona_created_at_comes_from_the_injected_clock() -> None:
    stamp = datetime(2020, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    request = MagicMock()
    request.user_id = "user-1"
    request.existing_profile = None
    request.signals = [
        ModelPersonaSignal(
            user_id="user-1",
            session_id="session-1",
            signal_type="vocabulary",
            evidence="used a term",
            inferred_value="0.5",
            confidence=0.9,
            emitted_at=stamp,
        )
    ]

    result = HandlerPersonaClassify(clock=lambda: stamp).handle(request)

    assert result.persona is not None
    assert result.persona.created_at == stamp


def test_semantic_handler_keeps_the_injected_clock() -> None:
    ticks = iter((1.0, 2.5))

    handler = HandlerSemanticCompute(container=MagicMock(), clock=lambda: next(ticks))

    assert handler._clock() == 1.0
    assert handler._clock() == 2.5
