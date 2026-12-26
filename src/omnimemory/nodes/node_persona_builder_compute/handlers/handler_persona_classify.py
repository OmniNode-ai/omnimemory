# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Persona classification handler — pure compute, no I/O.

Takes a batch of PersonaSignal events and an optional existing PersonaProfile,
produces an updated PersonaProfile using conservative update rules.

``HandlerPersonaClassify`` is the dispatch surface; ``classify_persona`` is the
pure function it delegates to and remains the standalone/test entry point.

CONSERVATISM RULES (prevent thrashing on weak evidence):
- technical_level: requires 3+ sessions with consistent high-confidence (>0.7)
  signals before changing level. One anomalous session does NOT shift the level.
- vocabulary_complexity: exponential moving average with alpha=0.2 (slow drift)
- preferred_tone: mode of last 10 signals. Allowed to shift faster.
- domain_familiarity: increment per-repo familiarity by 0.1 per session in that repo.
  This is FAMILIARITY (exposure), not expertise. Capped at 1.0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING

from omnimemory.enums import EnumPreferredTone, EnumTechnicalLevel
from omnimemory.models.persona import ModelPersonaSignal, ModelUserPersonaV1

from ..models import ModelPersonaClassifyRequest, ModelPersonaClassifyResult

if TYPE_CHECKING:
    from omnibase_core.container import ModelONEXContainer

__all__ = [
    "HandlerPersonaClassify",
    "classify_persona",
]

# Confidence threshold for signals to influence technical_level
_TECH_LEVEL_CONFIDENCE_THRESHOLD = 0.7

# Minimum sessions before technical_level can shift
_TECH_LEVEL_MIN_SESSIONS = 3

# EMA alpha for vocabulary_complexity
_VOCAB_EMA_ALPHA = 0.2

# Max signals to consider for tone mode
_TONE_WINDOW_SIZE = 10

# Per-session domain familiarity increment
_DOMAIN_INCREMENT = 0.1

# Domain familiarity cap
_DOMAIN_CAP = 1.0

# Default clock for the ``created_at`` stamp; callers inject their own.
_UTC_NOW: Callable[[], datetime] = partial(datetime.now, timezone.utc)


def classify_persona(
    request: ModelPersonaClassifyRequest,
    *,
    clock: Callable[[], datetime] = _UTC_NOW,
) -> ModelPersonaClassifyResult:
    """Incrementally update persona profile from new signals.

    No I/O, no side effects; the only time source is the injected ``clock``.
    """
    signals = request.signals
    existing = request.existing_profile

    if not signals:
        if existing is not None:
            return ModelPersonaClassifyResult(
                status="success",
                persona=existing,
                signals_processed=0,
            )
        return ModelPersonaClassifyResult(
            status="insufficient_data",
            signals_processed=0,
        )

    # Classify technical level
    technical_level = _classify_technical_level(signals, existing)

    # Classify vocabulary complexity
    vocabulary = _classify_vocabulary(signals, existing)

    # Classify preferred tone
    tone = _classify_tone(signals)

    # Update domain familiarity
    domains = _classify_domains(signals, existing)

    # Compute session count and version
    session_count = (existing.session_count if existing else 0) + 1
    persona_version = (existing.persona_version if existing else 0) + 1
    now = clock()

    persona = ModelUserPersonaV1(
        user_id=request.user_id,
        agent_id=existing.agent_id if existing else None,
        technical_level=technical_level,
        vocabulary_complexity=vocabulary,
        preferred_tone=tone,
        domain_familiarity=domains,
        session_count=session_count,
        persona_version=persona_version,
        created_at=now,
        rebuilt_from_signals=len(signals),
    )

    return ModelPersonaClassifyResult(
        status="success",
        persona=persona,
        signals_processed=len(signals),
    )


def _classify_technical_level(
    signals: list[ModelPersonaSignal],
    existing: ModelUserPersonaV1 | None,
) -> EnumTechnicalLevel:
    """Classify technical level with conservative update rules.

    Requires 3+ sessions with consistent high-confidence signals
    before changing level.
    """
    tech_signals = [
        s
        for s in signals
        if s.signal_type == "technical_level"
        and s.confidence >= _TECH_LEVEL_CONFIDENCE_THRESHOLD
    ]

    if not tech_signals:
        return existing.technical_level if existing else EnumTechnicalLevel.INTERMEDIATE

    # Count votes for each level
    votes: Counter[str] = Counter()
    for s in tech_signals:
        votes[s.inferred_value] += 1

    proposed_level_str = votes.most_common(1)[0][0]

    # Map string to enum
    level_map = {member.value: member for member in EnumTechnicalLevel}
    proposed_level = level_map.get(proposed_level_str, EnumTechnicalLevel.INTERMEDIATE)

    if existing is None:
        return proposed_level

    # Conservative: only shift if we have enough sessions
    if existing.session_count < _TECH_LEVEL_MIN_SESSIONS:
        return proposed_level

    if proposed_level != existing.technical_level:
        # Need strong consensus (majority of high-confidence signals agree)
        total_high_conf = len(tech_signals)
        proposed_count = votes[proposed_level_str]
        if proposed_count >= total_high_conf * 0.6:
            return proposed_level
        return existing.technical_level

    return proposed_level


def _classify_vocabulary(
    signals: list[ModelPersonaSignal],
    existing: ModelUserPersonaV1 | None,
) -> float:
    """Classify vocabulary complexity using EMA."""
    vocab_signals = [s for s in signals if s.signal_type == "vocabulary"]

    if not vocab_signals:
        return existing.vocabulary_complexity if existing else 0.5

    current = existing.vocabulary_complexity if existing else 0.5

    for s in vocab_signals:
        try:
            new_value = float(s.inferred_value)
            new_value = max(0.0, min(1.0, new_value))
            current = (_VOCAB_EMA_ALPHA * new_value) + (
                (1 - _VOCAB_EMA_ALPHA) * current
            )
        except ValueError:
            continue

    return round(current, 3)


def _classify_tone(signals: list[ModelPersonaSignal]) -> EnumPreferredTone:
    """Classify preferred tone as mode of recent signals."""
    tone_signals = [s for s in signals if s.signal_type == "preferred_tone"]

    if not tone_signals:
        return EnumPreferredTone.EXPLANATORY

    # Take most recent N signals
    recent = sorted(tone_signals, key=lambda s: s.emitted_at, reverse=True)[
        :_TONE_WINDOW_SIZE
    ]

    votes: Counter[str] = Counter()
    for s in recent:
        votes[s.inferred_value] += 1

    tone_str = votes.most_common(1)[0][0]

    tone_map = {member.value: member for member in EnumPreferredTone}
    return tone_map.get(tone_str, EnumPreferredTone.EXPLANATORY)


def _classify_domains(
    signals: list[ModelPersonaSignal],
    existing: ModelUserPersonaV1 | None,
) -> dict[str, float]:
    """Update domain familiarity from signals."""
    domains = dict(existing.domain_familiarity) if existing else {}

    domain_signals = [s for s in signals if s.signal_type == "domain_familiarity"]

    for s in domain_signals:
        domain = s.inferred_value
        current = domains.get(domain, 0.0)
        domains[domain] = min(current + _DOMAIN_INCREMENT, _DOMAIN_CAP)

    return domains


class HandlerPersonaClassify:
    """Dispatch handler for the persona-builder COMPUTE node.

    OMN-15268: ``contract.yaml`` has declared
    ``handler: {name: HandlerPersonaClassify, module: <this module>}`` since the
    node was written, but the class never existed — this module held only the
    ``classify_persona`` function and its private helpers, so the boot loader's
    ``getattr(module, "HandlerPersonaClassify")`` raised AttributeError and the
    ``classify`` route resolved to nothing. The contract reference was correct;
    the code was missing. Pointing the route at the bare function instead was not
    an option: ``classify_persona(request)`` has a required, default-less
    ``request`` parameter, which the boot ctor predicate reads as an
    unresolvable dependency (only ``event_bus``/``container``/``ownership_query``
    are injectable), so it would trade an unresolvable target for a quarantined
    one.

    Canonical def-B shape (CLAUDE.md rule 7a): ``handle(request: ModelX) -> ModelY``
    over the node's declared ``input_model``/``output_model``. ``handle`` is
    deliberately synchronous — this is a COMPUTE node with no I/O, and the
    auto-wiring dispatch callback awaits a handler result only when it is a
    coroutine. Behavior is delegated unchanged to :func:`classify_persona`, which
    stays the standalone/test entry point.
    """

    def __init__(
        self,
        container: ModelONEXContainer | None = None,
        *,
        clock: Callable[[], datetime] = _UTC_NOW,
    ) -> None:
        """Initialize the handler.

        Args:
            container: ONEX container, accepted for parity with the
                container-driven handler pattern and to keep the constructor
                boot-injectable. Classification is pure, so nothing is resolved
                from it; it is optional so the handler stays constructible in a
                unit test without standing up a container.
            clock: Source of the persona ``created_at`` stamp.
        """
        self._container = container
        self._clock = clock

    def handle(
        self, request: ModelPersonaClassifyRequest
    ) -> ModelPersonaClassifyResult:
        """Canonical def-B dispatch entrypoint for the ``classify`` operation.

        Args:
            request: Signals plus the optional existing profile to update.

        Returns:
            The updated persona snapshot, or an ``insufficient_data`` result.
        """
        return classify_persona(request, clock=self._clock)
