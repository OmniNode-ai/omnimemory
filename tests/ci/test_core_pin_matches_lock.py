# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-25507: the omnibase-core source names one revision everywhere.

pyproject.toml, uv.lock and the check-handshake workflow must all name the
dev-20261229235805-4deb63acedea tag. The ci.yml and .pre-commit-config.yaml
dev-merge tag references are checked too. The lock additionally records the
resolved commit, which the handshake workflow checks out by raw sha, so the
three references are only consistent when the sha extends the tag suffix.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_CORE_TAG = "dev-20261229235805-4deb63acedea"
CORE_GIT_URL = "https://github.com/OmniNode-ai/omnibase_core.git"
EXPECTED_CORE_GIT = f"{CORE_GIT_URL}?tag={EXPECTED_CORE_TAG}"
CORE_DEV_TAG_RE = re.compile(r"omnibase_core[^\s\"'@]*@(dev-\d{14}-[0-9a-f]{12})")
CORE_REPO_URL = "https://github.com/OmniNode-ai/omnibase_core"


def _core_dev_tags(text: str) -> list[str]:
    return CORE_DEV_TAG_RE.findall(text)


def _load_lock() -> dict:
    return tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))


def _lock_core_commit() -> str:
    lock = _load_lock()
    entries = [p for p in lock["package"] if p["name"] == "omnibase-core"]
    assert len(entries) == 1, (
        f"expected exactly one omnibase-core package entry, got {len(entries)}"
    )
    source = entries[0]["source"]["git"]
    prefix = f"{EXPECTED_CORE_GIT}#"
    assert source.startswith(prefix), f"unexpected omnibase-core source: {source}"
    commit = source[len(prefix) :]
    assert len(commit) == 40, f"expected a 40-hex commit after '#', got: {commit}"
    assert set(commit) <= set("0123456789abcdef"), f"commit is not hex: {commit}"
    return commit


def test_pyproject_sources_name_the_expected_tag() -> None:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    source = pyproject["tool"]["uv"]["sources"]["omnibase-core"]
    assert source["git"] == CORE_GIT_URL
    assert source["tag"] == EXPECTED_CORE_TAG


def test_lock_resolves_core_to_the_tagged_commit() -> None:
    commit = _lock_core_commit()
    tag_suffix = EXPECTED_CORE_TAG.rsplit("-", 1)[-1]
    assert commit.startswith(tag_suffix), (
        f"lock commit {commit} does not extend the tag suffix {tag_suffix}"
    )


def test_lock_manifest_override_names_the_expected_tag() -> None:
    lock = _load_lock()
    overrides = lock["manifest"]["overrides"]
    core = [o for o in overrides if o["name"] == "omnibase-core"]
    assert len(core) == 1, f"expected one omnibase-core override, got {len(core)}"
    assert core[0]["git"] == EXPECTED_CORE_GIT, f"manifest override: {core[0]['git']}"


def test_lock_requires_dist_names_the_expected_tag() -> None:
    lock = _load_lock()
    mem = [p for p in lock["package"] if p["name"] == "omninode-memory"]
    assert len(mem) == 1, f"expected one omninode-memory package, got {len(mem)}"
    reqs = mem[0]["metadata"]["requires-dist"]
    core = [r for r in reqs if r["name"] == "omnibase-core"]
    assert len(core) == 1, f"expected one omnibase-core requires-dist, got {len(core)}"
    assert core[0]["git"] == EXPECTED_CORE_GIT, f"requires-dist: {core[0]['git']}"


def test_handshake_workflow_pins_the_same_commit() -> None:
    commit = _lock_core_commit()
    workflow = (REPO_ROOT / ".github/workflows/check-handshake.yml").read_text(
        encoding="utf-8"
    )
    ref_lines = [
        line.strip()
        for line in workflow.splitlines()
        if line.strip().startswith("ref:")
    ]
    assert f"ref: {commit}" in ref_lines, (
        f"check-handshake.yml has no 'ref: {commit}' line; found {ref_lines}"
    )


def test_ci_workflow_core_dev_tags_name_the_expected_tag() -> None:
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    tags = _core_dev_tags(workflow)
    assert tags, "ci.yml has no omnibase_core dev-merge tag references"
    assert all(tag == EXPECTED_CORE_TAG for tag in tags), (
        f"ci.yml omnibase_core dev-merge tags differ from {EXPECTED_CORE_TAG}: {tags}"
    )


def test_pre_commit_core_dev_tags_name_the_expected_tag() -> None:
    path = REPO_ROOT / ".pre-commit-config.yaml"
    text = path.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    revs = [
        entry["rev"] for entry in config["repos"] if entry.get("repo") == CORE_REPO_URL
    ]
    tags = _core_dev_tags(text)
    assert revs, "no omnibase_core repos in .pre-commit-config.yaml"
    assert tags, ".pre-commit-config.yaml has no omnibase_core dev-merge tag references"
    assert all(rev == EXPECTED_CORE_TAG for rev in revs), (
        f".pre-commit-config.yaml omnibase_core revs differ from {EXPECTED_CORE_TAG}: {revs}"
    )
    assert all(tag == EXPECTED_CORE_TAG for tag in tags), (
        f".pre-commit-config.yaml omnibase_core dev-merge tags differ from {EXPECTED_CORE_TAG}: {tags}"
    )
