# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The CI steps that run an omnibase_core module run a checker (OMN-28350).

A module with no ``if __name__`` block is imported by ``python -m``, checks
nothing and exits 0.
"""

from __future__ import annotations

import importlib.util
import re
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

WORKFLOW_FILES = [
    WORKFLOWS / "ci.yml",
    WORKFLOWS / "url-authority-gate.yml",
    WORKFLOWS / "validate-validator-requirements.yml",
]

_MODULE_TARGET_RE = re.compile(r"-m\s+(omnibase_core\.[\w.]+)")
_IF_MAIN_RE = re.compile(r"^if __name__ ==", re.MULTILINE)

_CHECK_IDS = (
    "node_purity",
    "transport_import",
    "url_authority",
    "requirements_consumer",
)


def _is_comment_line(line: str) -> bool:
    return line.lstrip(" \t").startswith("#")


def _runnable_file(spec: ModuleSpec) -> Path | None:
    if spec.submodule_search_locations is not None:
        if spec.origin is None:
            return None
        main = Path(spec.origin).parent / "__main__.py"
        return main if main.is_file() else None
    if spec.origin is None:
        return None
    return Path(spec.origin)


def _is_silent_target(module: str) -> bool:
    try:
        spec = importlib.util.find_spec(module)
    except ModuleNotFoundError:
        return False
    if spec is None:
        return False
    runnable = _runnable_file(spec)
    if runnable is None:
        return False
    try:
        source = runnable.read_text(encoding="utf-8")
    except OSError:
        return False
    return _IF_MAIN_RE.search(source) is None


def test_memory_steps_run() -> None:
    judged: list[str] = []
    silent: list[str] = []
    for workflow in WORKFLOW_FILES:
        for lineno, line in enumerate(
            workflow.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if _is_comment_line(line):
                continue
            for module in _MODULE_TARGET_RE.findall(line):
                judged.append(module)
                if _is_silent_target(module):
                    silent.append(f"{workflow.name}:{lineno} {module}")
    assert len(judged) >= 4, f"expected at least 4 judged targets, got {len(judged)}"
    assert silent == [], (
        f"silent targets (runnable with no if __name__ block): {silent}"
    )
    judged_set = set(judged)
    for check_id in _CHECK_IDS:
        expected = (
            f"omnibase_core.nodes.node_{check_id}_check_compute."
            f"runtime_{check_id}_check"
        )
        assert expected in judged_set, f"missing judged target {expected!r}"
