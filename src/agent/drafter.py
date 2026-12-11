"""Deep thread analysis, persona-driven comment drafting, and revision loop."""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel

from src.browser.actions import ThreadContext
from src.config import LLMGateway, PersonaConfig, SubredditRule
from src.memory.vector_store import VectorMemory

logger = logging.getLogger(__name__)


class ThreadAnalysis(BaseModel):
    op_intent: str = "discussion"
    topic_summary: str = ""
    insight: str = ""
    relevance: str = "medium"
    worth_commenting: bool = True
    recommended_angle: str = ""


async def analyze_thread(
    *,
    thread: ThreadContext,
    persona: PersonaConfig,
    llm: LLMGateway,
) -> ThreadAnalysis:
    """Step 3 deep analysis: understand OP intent, community tone, and extract market insights."""
    top_comments_block = "\n".join(
        f"- u/{c.author or 'anon'} ({c.score} pts): {c.text[:260]}"
        for c in thread.top_comments[:6]
    ) or "(No comments yet)"

    system_prompt = (
        "You are analyzing a Reddit thread before deciding whether/how to reply and logging market insights.\n"
        f"Focus areas: {', '.join(persona.interests)}\n\n"
        "Respond strictly in JSON with keys:\n"
        "- op_intent: 'problem_solving' | 'discussion' | 'experience_sharing' | 'feedback_request'\n"
        "- topic_summary: 1 concise sentence summarizing what OP is actually asking or sharing.\n"
        "- insight: 1-2 sentences capturing any useful signal about user preferences, tool pros/cons "
        "(SaaS, AI, Agents, Context, Notion, Town AI, etc.), pain points, or industry shifts—or 'none'.\n"
        "- relevance: 'high' | 'medium' | 'low'\n"
        "- worth_commenting: boolean (true only if we can add genuine value without repeating existing comments)\n"
        "- recommended_angle: 1 sentence on the sharpest angle to reply from (empty if not worth commenting)."
    )
    user_prompt = (
        f"Subreddit: r/{thread.subreddit}\n"
        f"Title: {thread.title}\n"
        f"OP Body:\n{thread.body[:1200] or '(no body text)'}\n\n"
        f"Existing Top Comments:\n{top_comments_block}"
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
        cleaned = raw.strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        data = json.loads(cleaned)
        return ThreadAnalysis(
            op_intent=str(data.get("op_intent", "discussion")),
            topic_summary=str(data.get("topic_summary", thread.title))[:220],
            insight=str(data.get("insight", "none"))[:400],
            relevance=str(data.get("relevance", "medium")),
            worth_commenting=bool(data.get("worth_commenting", True)),
            recommended_angle=str(data.get("recommended_angle", "")),
        )
    except Exception as exc:
        logger.debug("ThreadAnalysis JSON parse fallback (%s): %s", exc, raw)
        return ThreadAnalysis(topic_summary=thread.title[:200], insight="none")


async def draft_comment(
    *,
    thread: ThreadContext,
    angle: str,
    subreddit_rule: SubredditRule,
    persona: PersonaConfig,
    llm: LLMGateway,
    vector_memory: VectorMemory,
    analysis: ThreadAnalysis | None = None,
) -> str:
    """Step 4: Generate a natural, high-karma, non-AI Reddit comment."""
    seed_query = f"{thread.title}\n{angle}\n{thread.body[:400]}"
    similar_past = vector_memory.find_similar(seed_query, top_k=3)
    past_block = ""
    if similar_past:
        snippets = "\n".join(f"- {m['text'][:240]}" for m in similar_past)
        past_block = (
            "\n\nYour recent/similar past comments (DO NOT repeat these stories, phrasing, or points):\n"
            f"{snippets}"
        )

    top_comments_block = "\n".join(
        f"- u/{c.author or 'anon'} ({c.score} pts): {c.text[:300]}"
        for c in thread.top_comments[:6]
    ) or "(No comments yet)"

    intent_hint = f"\nOP Intent: {analysis.op_intent} — {analysis.topic_summary}" if analysis else ""

    system_prompt = (
        f"You are {persona.name} ({persona.handle_hint}, {persona.age_bracket}, {persona.location_vibe}).\n"
        f"Backstory: {persona.backstory.strip()}\n\n"
        "REDDIT COMMENTING CONSTRAINTS (CRITICAL FOR KARMA & AUTHENTICITY):\n"
        "- Match OP's actual question/intent—never react just to keywords.\n"
        "- Focus on 1-2 sharp, concrete points. Don't try to explain everything.\n"
        "- Match the subreddit's casual tone. Be direct, specific, and relatable so readers upvote and reply.\n"
        "- Write like a real human Redditor typing quickly: imperfect casual rhythm, contractions, occasional blunt phrasing when it fits—never sanitized, corporate, or essay-like.\n"
        "- Reference something specific from the post or existing comments so it clearly isn't a generic bot reply.\n"
        "- Leave an opening for conversation or follow-up when natural.\n"
        "- Do NOT tag or @-mention users (no 'u/name'); refer to them naturally ('the top comment', 'OP').\n"
        "- Avoid em-dashes; use commas or periods instead.\n"
        f"Tone:\n" + "\n".join(f"- {t}" for t in persona.tone) + "\n\n"
        f"Style rules:\n" + "\n".join(f"- {r}" for r in persona.style_rules) + "\n\n"
        f"Forbidden topics:\n" + "\n".join(f"- {f}" for f in persona.forbidden_topics) + "\n\n"
        f"NEVER use any of these phrases: {', '.join(persona.banned_phrases)}.\n"
        f"Subreddit r/{subreddit_rule.name} rules: {'; '.join(subreddit_rule.custom_rules)}\n\n"
        "Output ONLY the raw Reddit comment text—no preamble, no quotes, no meta-commentary."
    )

    user_prompt = (
        f"Post in r/{thread.subreddit}: {thread.title}{intent_hint}\n"
        f"OP body:\n{thread.body[:1200] or '(link/title-only post)'}\n\n"
        f"Top existing comments:\n{top_comments_block}\n\n"
        f"Angle to take: {angle or 'Add a concise, practical observation.'}"
        f"{past_block}"
    )

    return await llm.complete(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        tier="draft",
        temperature=0.72,
        max_tokens=4000,
        json_mode=False,
    )


async def revise_draft(
    *,
    draft_text: str,
    reasons: list[str],
    persona: PersonaConfig,
    llm: LLMGateway,
) -> str:
    """Step 5 personalization review loop: rewrite a flagged draft to fix quality-gate issues."""
    return await llm.complete(
        system_prompt=(
            f"You are {persona.name}. Rewrite the Reddit comment below so it sounds 100% like a real, "
            f"casual human Redditor and fixes ALL of these issues:\n"
            + "\n".join(f"- {r}" for r in reasons)
            + "\n\nOutput ONLY the revised comment text."
        ),
        user_prompt=draft_text,
        tier="draft",
        temperature=0.65,
        max_tokens=4000,
        json_mode=False,
    )
