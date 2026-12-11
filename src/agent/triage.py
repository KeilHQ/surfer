"""Thread triage module: decides SKIP vs ENGAGE with a ~85-90% skip rate."""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel

from src.browser.actions import FeedPost
from src.config import LLMGateway, PersonaConfig, SubredditRule

logger = logging.getLogger(__name__)


class TriageDecision(BaseModel):
    decision: Literal["SKIP", "ENGAGE"]
    reason: str
    angle: str = ""


def _parse_json_object(raw: str) -> dict:
    """Extract a JSON object even if wrapped in markdown fences or extra text."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


async def triage_post(
    *,
    post: FeedPost,
    subreddit_rule: SubredditRule,
    persona: PersonaConfig,
    llm: LLMGateway,
    target_skip_rate: float = 0.88,
) -> TriageDecision:
    """Evaluate whether the persona should SKIP or ENGAGE with a feed post."""
    if "comment" not in subreddit_rule.allowed_actions:
        return TriageDecision(
            decision="SKIP",
            reason=f"r/{subreddit_rule.name} is configured as read-only.",
        )

    if post.score and post.score < subreddit_rule.min_post_score:
        return TriageDecision(
            decision="SKIP",
            reason=f"Post score ({post.score}) below minimum ({subreddit_rule.min_post_score}).",
        )

    if post.num_comments > 150:
        return TriageDecision(
            decision="SKIP",
            reason=f"Too many existing comments ({post.num_comments}); low visibility for karma/conversation.",
        )

    system_prompt = (
        f"You are the triage filter for an active Reddit commenter persona named {persona.name}.\n"
        f"Interests: {', '.join(persona.interests)}\n"
        f"Forbidden topics: {', '.join(persona.forbidden_topics)}\n"
        f"Subreddit rules for r/{subreddit_rule.name}: {'; '.join(subreddit_rule.custom_rules)}\n\n"
        f"Goal: Be an active, thoughtful commenter—ENGAGE on most posts that make sense for our persona "
        f"(SaaS, AI, Agents, Context, Notion, Town AI, workflows, tech, startups, productivity) where "
        f"we can add a genuine, relatable 1-2 point insight, feedback, or experience that attracts readers and karma "
        f"(aim for only ~{int(target_skip_rate * 100)}% SKIP rate).\n"
        f"Choose SKIP only if the post is off-topic, on a forbidden topic, pure meme/spam, or we have nothing useful to say.\n"
        f"Return ONLY a compact JSON object with exactly 3 keys: "
        f'{{"decision": "SKIP" or "ENGAGE", "reason": "short 1-sentence reason", "angle": "1-sentence angle or empty string"}}. '
        f"Do NOT echo the post title, score, or snippet."
    )

    user_prompt = (
        f"Subreddit: r/{subreddit_rule.name}\n"
        f"Title: {post.title}\n"
        f"Score: {post.score} | Comments: {post.num_comments} | Age: "
        f"{'?' if post.age_hours is None else f'{post.age_hours:.1f}h'} | Engagement: {post.engagement}\n"
        f"Snippet: {post.snippet[:350]}"
    )

    raw = await llm.complete(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tier="triage",
        temperature=0.2,
        max_tokens=4000,
        json_mode=True,
    )

    try:
        data = _parse_json_object(raw)
        decision = str(data.get("decision", "SKIP")).upper()
        if decision not in ("SKIP", "ENGAGE"):
            decision = "SKIP"
        return TriageDecision(
            decision=decision,  # type: ignore[arg-type]
            reason=str(data.get("reason", "")).strip() or "No reason provided",
            angle=str(data.get("angle", "")).strip(),
        )
    except Exception as exc:
        logger.warning("Failed to parse triage JSON (%s): %s", exc, raw)
        return TriageDecision(decision="SKIP", reason="Triage parse fallback -> SKIP")
