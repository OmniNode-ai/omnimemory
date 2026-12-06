# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26983: omnimemory must not depend on supabase.

supabase pulls ``realtime``, which requires ``websockets<16`` and blocks the
patched websockets from locking. No source in the tree imports supabase, so the
dependency is dead weight that holds the security patch back.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Packages in the supabase family; ``realtime`` is the one capping websockets<16.
_BLOCKING_PACKAGES = frozenset(
    {
        "supabase",
        "supabase-auth",
        "supabase-functions",
        "supabase-py",
        "realtime",
        "postgrest",
        "storage3",
    }
)


def _normalise(name: str) -> str:
    return name.lower().replace("_", "-")


@pytest.mark.unit
def test_no_supabase_imported_by_any_source() -> None:
    offenders: list[str] = []
    for root in ("src", "tests", "scripts", "examples"):
        for path in (REPO_ROOT / root).rglob("*.py"):
            if path == Path(__file__).resolve():
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules: list[str] = []
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                if any(m.split(".")[0] == "supabase" for m in modules):
                    offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


@pytest.mark.unit
def test_pyproject_declares_no_supabase() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    declared: list[str] = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        declared.extend(extra)
    for group in data.get("dependency-groups", {}).values():
        declared.extend(item for item in group if isinstance(item, str))
    offenders = [d for d in declared if _normalise(d).startswith("supabase")]
    assert offenders == []


@pytest.mark.unit
def test_lock_names_no_package_requiring_websockets_below_16() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    names = {_normalise(p["name"]) for p in lock["package"]}
    present = sorted(names & _BLOCKING_PACKAGES)
    assert present == []
