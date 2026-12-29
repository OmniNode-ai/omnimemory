# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Descriptor-sourced policy values are held to their declared limits (OMN-28693)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from omnimemory.models.config import ModelSemanticComputePolicyConfig

_PREFIX = "OMNIMEMORY_"


@pytest.mark.unit
class TestSemanticComputePolicyConfigDescriptorLimits:
    @pytest.mark.parametrize("field", ["default_embedding_model", "default_llm_model"])
    @pytest.mark.parametrize("value", ["", "  "])
    def test_blank_default_model_is_refused_on_its_own_field(
        self, monkeypatch: pytest.MonkeyPatch, field: str, value: str
    ) -> None:
        monkeypatch.setenv(_PREFIX + field.upper(), value)
        with pytest.raises(ValidationError) as caught:
            ModelSemanticComputePolicyConfig()
        assert (field,) in [error["loc"] for error in caught.value.errors()]

    @pytest.mark.parametrize(
        "field", ["allowed_embedding_models", "allowed_llm_models"]
    )
    @pytest.mark.parametrize("value", ["", "  ", " , ,"])
    def test_blank_model_list_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, field: str, value: str
    ) -> None:
        monkeypatch.setenv(_PREFIX + field.upper(), value)
        with pytest.raises(ValidationError, match=field):
            ModelSemanticComputePolicyConfig()

    @pytest.mark.parametrize(
        "field", ["allowed_embedding_models", "allowed_llm_models"]
    )
    def test_blank_name_inside_a_passed_list_is_refused(self, field: str) -> None:
        with pytest.raises(ValidationError) as caught:
            ModelSemanticComputePolicyConfig.model_validate({field: [""]})
        assert (field, 0) in [error["loc"] for error in caught.value.errors()]

    def test_every_descriptor_field_validates_its_default(self) -> None:
        sourced = {
            name
            for name, info in ModelSemanticComputePolicyConfig.model_fields.items()
            if info.default_factory is not None
        }
        assert sourced == {
            "health_check_timeout_seconds",
            "allowed_embedding_models",
            "default_embedding_model",
            "allowed_llm_models",
            "default_llm_model",
        }
        assert ModelSemanticComputePolicyConfig.model_config.get("validate_default")
