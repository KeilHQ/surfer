"""Deterministic engagement scoring used to pick which posts are worth reading in full."""

from __future__ import annotations

from datetime import datetime, timezone


def parse_age_hours(created_iso: str, now: datetime | None = None) -> float | None:
    """Convert Reddit's `created-timestamp` attribute (ISO 8601) into the post's age in hours."""
    if not created_iso:
        return None
    try:
        created = datetime.fromisoformat(created_iso.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    return max(0.0, (current - created).total_seconds() / 3600.0)


def engagement_score(score: int, num_comments: int, age_hours: float | None) -> float:
    """Engagement velocity with time decay (Hacker-News style).

    Comments count double because they signal an active conversation we could join.
    Unknown age is treated as 6h so the post is neither favored nor buried.
    """
    age = 6.0 if age_hours is None else age_hours
    raw = max(score, 0) + 2 * max(num_comments, 0)
    return round(raw / (age + 2.0) ** 1.2, 3)
