# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27932: every omnibase_core hook rev names the tag the source pin names.

The dependency-pins check refuses a hook rev more than 14 release tags behind
core. Keeping every omnibase_core rev in .pre-commit-config.yaml (and the git
reference of the local hook) on the tag in pyproject's uv source keeps the
repository one release stream behind at most.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_URL = "https://github.com/OmniNode-ai/omnibase_core"
REV_PATTERN = re.compile(
    r"^\s*-\s*repo:\s*" + re.escape(CORE_URL) + r"\s*\n\s*rev:\s*(\S+)", re.MULTILINE
)
GIT_REF_PATTERN = re.compile(r"omnibase_core@(dev-[0-9]{14}-[0-9a-f]{12})")


def _source_tag() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    return str(pyproject["tool"]["uv"]["sources"]["omnibase-core"]["tag"])


def test_every_core_hook_rev_names_the_source_tag() -> None:
    config = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    revs = REV_PATTERN.findall(config) + GIT_REF_PATTERN.findall(config)
    assert revs, "no omnibase_core hook rev found"
    stale = sorted({rev for rev in revs if rev != _source_tag()})
    assert not stale, f"hook revs off the source tag {_source_tag()}: {stale}"
