"""Quality gate: anti-AI-slop filter, persona/subreddit rule checks, and semantic deduplication."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import PersonaConfig
from src.memory.vector_store import VectorMemory

DEFAULT_AI_SLOP_PATTERNS = [
    r"\bas an ai\b",
    r"\bdelve into\b",
    r"\btapestry\b",
    r"\bgame[- ]changer\b",
    r"\bin today's fast[- ]paced\b",
    r"\bit'?s worth noting\b",
    r"\blet'?s break this down\b",
    r"\bi hope this helps!?\b",
    r"\bfeel free to reach out\b",
    r"^great question[!.,]",
    r"^that'?s a really interesting",
]

URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)


@dataclass
class QualityGateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    similarity_score: float = 0.0
    matched_comment: str | None = None


def evaluate_draft(
    *,
    draft_text: str,
    persona: PersonaConfig,
    vector_memory: VectorMemory | None = None,
    similarity_threshold: float = 0.82,
    min_length: int = 15,
    max_length: int = 1500,
    allow_links: bool = False,
) -> QualityGateResult:
    """Run deterministic anti-slop, rule, and semantic-similarity checks on a draft."""
    reasons: list[str] = []
    text = draft_text.strip()

    if len(text) < min_length:
        reasons.append(f"Draft too short ({len(text)} < {min_length} chars).")
    if len(text) > max_length:
        reasons.append(f"Draft too long ({len(text)} > {max_length} chars).")

    lowered = text.lower()

    # Check persona-configured banned phrases
    for phrase in persona.banned_phrases:
        if phrase.lower() in lowered:
            reasons.append(f"Contains banned phrase: '{phrase}'.")

    # Check common AI-slop regexes
    for pattern in DEFAULT_AI_SLOP_PATTERNS:
        if re.search(pattern, lowered, flags=re.MULTILINE):
            reasons.append(f"Matches AI-slop pattern: {pattern}.")

    # Check excessive em-dashes or bullet-list formatting
    if text.count("—") >= 3:
        reasons.append("Excessive em-dash usage (>= 3).")

    bullet_lines = sum(
        1 for line in text.splitlines() if re.match(r"^\s*([-*]|\d+\.)\s+", line)
    )
    if bullet_lines > 4:
        reasons.append(f"Too many bullet/numbered list items ({bullet_lines}).")

    if not allow_links and URL_PATTERN.search(text):
        reasons.append("Contains external URL (disallowed to prevent promo/spam).")

    # Semantic similarity check against past comments
    similarity_score = 0.0
    matched_comment: str | None = None
    if vector_memory is not None and text:
        similarity_score, matched_comment = vector_memory.max_similarity(text)
        if similarity_score >= similarity_threshold:
            reasons.append(
                f"Too similar to a past comment (similarity={similarity_score:.2f} >= {similarity_threshold:.2f})."
            )

    return QualityGateResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        similarity_score=similarity_score,
        matched_comment=matched_comment,
    )
