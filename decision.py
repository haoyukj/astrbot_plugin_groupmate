"""Pure decision helpers for the group-chat companion plugin.

This module deliberately has no AstrBot imports so the risky parts of the
decision policy can be unit-tested without starting an AstrBot instance.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

VALID_TARGETS = {"bot", "member", "group", "unclear"}
VALID_ACTIONS = {"reply", "interject", "ignore"}

IMAGE_FOLLOWUP_PATTERNS = (
    r"这(?:是)?啥",
    r"这(?:是)?什么(?:东西)?",
    r"啥(?:意思)?",
    r"(?:这(?:是)?)?什么意思",
    r"这咋回事",
    r"怎么回事",
    r"有人(?:看得懂|懂|知道)吗",
)


@dataclass(frozen=True)
class ChatDecision:
    """The classifier's normalized decision."""

    target: str = "unclear"
    action: str = "ignore"
    confidence: float = 0.0
    reason: str = ""
    needs_search: bool = False
    search_query: str = ""


@dataclass(frozen=True)
class DecisionPolicy:
    """Thresholds used after the semantic classifier has answered."""

    reply_confidence: float = 0.68
    interject_confidence: float = 0.84
    direct_reply_cooldown_seconds: float = 2.0
    interject_cooldown_seconds: float = 90.0
    allow_interject: bool = True
    interject_probability: float = 0.35


@dataclass(frozen=True)
class ActionResult:
    """Final policy result and a short diagnostic reason."""

    should_respond: bool
    mode: str = "ignore"
    reason: str = ""


def clamp(value: Any, minimum: float, maximum: float, fallback: float) -> float:
    """Convert *value* to float and keep it in a safe interval."""

    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(minimum, min(maximum, parsed))


def is_image_followup_question(text: str) -> bool:
    """Return whether *text* is a short question referring to a recent image."""

    normalized = re.sub(r"\s+", "", str(text or "")).strip()
    if not normalized or len(normalized) > 20:
        return False
    suffix = r"[啊呀呢嘛么吧哈？?！!。~～]*"
    return any(re.fullmatch(pattern + suffix, normalized) for pattern in IMAGE_FOLLOWUP_PATTERNS)


def parse_classifier_response(raw: str) -> ChatDecision:
    """Parse a model JSON response, failing closed to ``ignore``.

    Models occasionally wrap JSON in a Markdown fence or add one sentence
    around it. We accept the first complete-looking object but never infer an
    affirmative action from malformed output.
    """

    if not isinstance(raw, str) or not raw.strip():
        return ChatDecision(reason="empty classifier response")

    text = raw.strip()
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE
    )
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return ChatDecision(reason="classifier did not return JSON")
        text = text[start : end + 1]

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return ChatDecision(reason="invalid classifier JSON")
    if not isinstance(payload, dict):
        return ChatDecision(reason="classifier JSON is not an object")

    target = str(payload.get("target", "unclear")).strip().lower()
    action = str(payload.get("action", "ignore")).strip().lower()
    if target not in VALID_TARGETS:
        target = "unclear"
    if action not in VALID_ACTIONS:
        action = "ignore"

    # A reply is only valid when the model also says the bot is the addressee.
    # This guards against a common failure where "reply" means "someone should
    # answer" rather than "the bot should answer".
    if action == "reply" and target != "bot":
        action = "ignore"

    reason = str(payload.get("reason", "")).strip()[:300]
    search_query = str(payload.get("search_query", "")).strip()[:200]
    needs_search = payload.get("needs_search", False)
    if isinstance(needs_search, str):
        needs_search = needs_search.strip().lower() in {"1", "true", "yes", "是"}

    return ChatDecision(
        target=target,
        action=action,
        confidence=clamp(payload.get("confidence"), 0.0, 1.0, 0.0),
        reason=reason,
        needs_search=bool(needs_search),
        search_query=search_query,
    )


def choose_action(
    decision: ChatDecision,
    policy: DecisionPolicy,
    *,
    seconds_since_bot_reply: float,
    seconds_since_interjection: float,
    probability_roll: float,
    direct_signal: bool = False,
) -> ActionResult:
    """Apply deterministic anti-spam policy to a semantic decision."""

    if decision.action == "reply" and decision.target == "bot":
        threshold = (
            min(policy.reply_confidence, 0.55)
            if direct_signal
            else policy.reply_confidence
        )
        if decision.confidence < threshold:
            return ActionResult(False, reason="reply confidence below threshold")
        if seconds_since_bot_reply < policy.direct_reply_cooldown_seconds:
            return ActionResult(False, reason="direct reply cooldown")
        return ActionResult(True, mode="reply", reason="message targets the bot")

    if decision.action == "interject":
        if not policy.allow_interject:
            return ActionResult(False, reason="interjection disabled")
        if decision.confidence < policy.interject_confidence:
            return ActionResult(False, reason="interjection confidence below threshold")
        if seconds_since_bot_reply < policy.interject_cooldown_seconds:
            return ActionResult(False, reason="bot recently spoke")
        if seconds_since_interjection < policy.interject_cooldown_seconds:
            return ActionResult(False, reason="interjection cooldown")
        if probability_roll >= policy.interject_probability:
            return ActionResult(False, reason="interjection probability gate")
        return ActionResult(True, mode="interject", reason="useful natural opening")

    return ActionResult(False, reason="classifier chose silence")


def format_transcript(turns: list[str], max_chars: int = 6000) -> str:
    """Join recent turns while bounding prompt size and preserving recency."""

    cleaned = [" ".join(str(turn).split()) for turn in turns if str(turn).strip()]
    transcript = "\n".join(cleaned)
    if len(transcript) <= max_chars:
        return transcript
    return "[较早消息已省略]\n" + transcript[-max_chars:]
