# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26961: the pin change's contract carries no criterion the live ticket lacks.

OMN-26961 carries AC1 to AC3 (the criteria-drift work). The pin change
delivers none of them, so contracts/OMN-26961.yaml must not declare or bind a
criterion label of its own (it once declared AC4, which the ticket never had,
and the hand-off refused it as `deleted=AC4`). Its evidence item is bound by
id and check only.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26961.yaml"
LIVE_LABELS = frozenset({"AC1", "AC2", "AC3"})


def _contract() -> dict:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))


def test_contract_declares_no_criterion_the_ticket_lacks() -> None:
    declared = {
        a["id"]
        for req in _contract()["requirements"]
        for a in req.get("acceptance", [])
    }
    assert declared <= LIVE_LABELS, (
        f"declares labels absent from the ticket: {declared - LIVE_LABELS}"
    )


def test_evidence_items_bind_no_criterion_the_ticket_lacks() -> None:
    bound = {
        label
        for item in _contract()["dod_evidence"]
        for label in item.get("binds_ac", [])
    }
    assert bound <= LIVE_LABELS, (
        f"binds labels absent from the ticket: {bound - LIVE_LABELS}"
    )


def test_contract_keeps_its_own_evidence_item() -> None:
    ids = {item["id"] for item in _contract()["dod_evidence"]}
    assert "dod-omn26961-core-pin-2c741fd4bdc5" in ids
