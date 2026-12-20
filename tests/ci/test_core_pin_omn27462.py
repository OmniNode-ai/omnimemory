# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27462: the lock keeps omnibase-infra within the dependency-pins policy.

The dependency-pins check allows a pin at most 3 releases behind the newest
published release (0.38.108 when this was last moved, OMN-21478), so the lock must resolve
omnibase-infra to 0.38.105 or newer.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
MIN_INFRA_VERSION = (0, 38, 105)


def test_lock_keeps_omnibase_infra_within_policy() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    entries = [p for p in lock["package"] if p["name"] == "omnibase-infra"]
    assert len(entries) == 1, f"expected one omnibase-infra entry, got {len(entries)}"
    version = tuple(int(part) for part in entries[0]["version"].split("."))
    assert version >= MIN_INFRA_VERSION, f"omnibase-infra locked at {version}"
