"""Unit tests for the quality gate, config loading, SQLite persistence, and trackers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.quality_gate import evaluate_draft
from src.config import PersonaConfig, load_persona, load_subreddits
from src.memory.db import Database
from src.memory.tracker import DailyTracker


class _StubVectorMemory:
    def __init__(self, score: float = 0.0, matched: str | None = None) -> None:
        self._score = score
        self._matched = matched

    def max_similarity(self, text: str) -> tuple[float, str | None]:
        return self._score, self._matched


def _sample_persona() -> PersonaConfig:
    return PersonaConfig(
        name="Alex",
        banned_phrases=["delve into", "game-changer", "it's worth noting"],
    )


def test_quality_gate_accepts_natural_comment() -> None:
    res = evaluate_draft(
        draft_text=(
            "Had a similar issue with SQLite WAL locks on a small home server. "
            "Setting busy_timeout=5000 fixed most of the sporadic write errors for me."
        ),
        persona=_sample_persona(),
        vector_memory=_StubVectorMemory(score=0.25),  # type: ignore[arg-type]
    )
    assert res.passed is True
    assert res.reasons == []


def test_quality_gate_rejects_banned_phrase_and_ai_slop() -> None:
    res = evaluate_draft(
        draft_text="Great question! Let's delve into why this is a game-changer for your setup.",
        persona=_sample_persona(),
    )
    assert res.passed is False
    assert any("banned phrase" in r.lower() for r in res.reasons)
    assert any("ai-slop" in r.lower() for r in res.reasons)


def test_quality_gate_rejects_links_and_excessive_em_dashes() -> None:
    res = evaluate_draft(
        draft_text="Check this out — it works — really well — see https://example.com for details.",
        persona=_sample_persona(),
    )
    assert res.passed is False
    assert any("em-dash" in r.lower() for r in res.reasons)
    assert any("url" in r.lower() for r in res.reasons)


def test_quality_gate_rejects_high_semantic_similarity() -> None:
    res = evaluate_draft(
        draft_text="I switched my home server to Caddy last year and never looked back.",
        persona=_sample_persona(),
        vector_memory=_StubVectorMemory(
            score=0.91,
            matched="I moved my homelab over to Caddy last year and haven't touched nginx since.",
        ),  # type: ignore[arg-type]
        similarity_threshold=0.82,
    )
    assert res.passed is False
    assert res.similarity_score == 0.91
    assert any("similar" in r.lower() for r in res.reasons)


def test_yaml_configs_load_cleanly() -> None:
    persona = load_persona()
    subreddits = load_subreddits()
    assert persona.name == "Alex"
    assert len(subreddits.subreddits) >= 1


@pytest.mark.asyncio
async def test_sqlite_db_crud(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    await db.init()
    try:
        assert await db.has_seen_post("abc123") is False
        await db.mark_post_seen(
            post_id="abc123",
            subreddit="selfhosted",
            title="Docker compose backup tips",
            url="https://www.reddit.com/r/selfhosted/comments/abc123/test/",
            decision="ENGAGE",
            reason="Relevant to home lab",
        )
        assert await db.has_seen_post("abc123") is True

        opp_id = await db.create_opportunity(
            post_id="abc123",
            subreddit="selfhosted",
            title="Docker compose backup tips",
            url="https://www.reddit.com/r/selfhosted/comments/abc123/test/",
            score=40,
            num_comments=12,
            age_hours=3.0,
            engagement=7.5,
            suggested_comment="I run restic via a systemd timer every night and it has been rock solid.",
            quality_notes="PASSED",
        )
        # Re-inserting the same post must not create a duplicate.
        assert await db.create_opportunity(
            post_id="abc123", subreddit="selfhosted", title="t", url="u"
        ) == opp_id
        await db.create_opportunity(
            post_id="low1", subreddit="selfhosted", title="Low", url="u2", engagement=0.5
        )

        ranked = await db.list_opportunities(status="new")
        assert [o["post_id"] for o in ranked] == ["abc123", "low1"]  # highest engagement first

        await db.update_opportunity_comment(opp_id, "edited comment")
        await db.update_opportunity_status(opp_id, "posted")
        opp = await db.get_opportunity(opp_id)
        assert opp is not None
        assert opp["status"] == "posted"
        assert opp["suggested_comment"] == "edited comment"

        await db.log_action(session_id="s1", action_type="read", subreddit="selfhosted", post_id="abc123")
        await db.log_action(session_id="s1", action_type="browse", subreddit="selfhosted")
        await db.touch_subreddit("selfhosted")
        stats = await db.get_stats()
        assert stats["opps_posted"] == 1
        assert stats["opps_new"] == 1
        assert stats["threads_read"] == 1
        assert stats["feeds_scanned"] == 1

        breakdown = await db.get_subreddit_breakdown()
        assert len(breakdown) == 1
        assert breakdown[0]["subreddit"] == "selfhosted"
        assert breakdown[0]["opportunities"] == 2
    finally:
        await db.close()


def test_daily_tracker_writes_logs_and_insights(tmp_path: Path) -> None:
    tracker = DailyTracker(base_dir=tmp_path / "tracking")
    tracker.log_thread_exploration(
        subreddit="SaaS",
        title="How are teams using AI agents?",
        url="https://www.reddit.com/r/SaaS/comments/xyz/test/",
        op_intent="discussion",
        topic_summary="Asking about AI agent adoption in SaaS.",
        insight="Users prefer deterministic tool-calling over open-ended autonomous loops.",
        relevance_score="high",
    )
    tracker.log_opportunity(
        subreddit="SaaS",
        title="How are teams using AI agents?",
        url="https://www.reddit.com/r/SaaS/comments/xyz/test/",
        score=40,
        num_comments=12,
        age_hours=3.0,
        engagement=7.5,
        angle="Narrow tool calls first",
        suggested_comment="Most teams I've seen start with narrow tool calls before letting agents loop.",
    )
    r_log, i_log = tracker.read_today_logs()
    assert "How are teams using AI agents?" in r_log
    assert "deterministic tool-calling" in i_log
    assert "narrow tool calls" in tracker.opportunities_log_path().read_text(encoding="utf-8")
