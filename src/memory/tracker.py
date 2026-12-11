"""Daily Markdown activity tracking, insight extraction, and AI summary generator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT, LLMGateway


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now_hhmm() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M")


class DailyTracker:
    """Writes human-readable daily Reddit activity and extracted industry insights."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or (PROJECT_ROOT / "tracking")
        self.reddit_dir = self.base_dir / "reddit"
        self.insights_dir = self.base_dir / "insights"
        self.summaries_dir = self.base_dir / "summaries"
        self.opportunities_dir = self.base_dir / "opportunities"
        self.reddit_dir.mkdir(parents=True, exist_ok=True)
        self.insights_dir.mkdir(parents=True, exist_ok=True)
        self.summaries_dir.mkdir(parents=True, exist_ok=True)
        self.opportunities_dir.mkdir(parents=True, exist_ok=True)

    def reddit_log_path(self, date_str: str | None = None) -> Path:
        d = date_str or _today_str()
        path = self.reddit_dir / f"{d}.md"
        if not path.exists():
            path.write_text(
                f"# Reddit Activity Log — {d}\n\n"
                f"## Explorations\n\n",
                encoding="utf-8",
            )
        return path

    def insights_log_path(self, date_str: str | None = None) -> Path:
        d = date_str or _today_str()
        path = self.insights_dir / f"{d}.md"
        if not path.exists():
            path.write_text(
                f"# Extracted Industry & User Insights — {d}\n\n"
                f"Focus: SaaS, AI, Agents, Context, Notion, Town AI, workflows, pros & cons.\n\n",
                encoding="utf-8",
            )
        return path

    def log_thread_exploration(
        self,
        *,
        subreddit: str,
        title: str,
        url: str,
        op_intent: str,
        topic_summary: str,
        insight: str,
        relevance_score: str = "medium",
    ) -> None:
        """Record a read thread and any extracted SaaS/AI/tech insight."""
        hhmm = _now_hhmm()
        r_path = self.reddit_log_path()
        with r_path.open("a", encoding="utf-8") as f:
            f.write(
                f"### [{hhmm} UTC] r/{subreddit} (Read)\n"
                f"- **Post**: [{title}]({url})\n"
                f"- **OP Intent**: {op_intent}\n"
                f"- **Topic Summary**: {topic_summary}\n"
                f"- **Insight**: {insight}\n\n"
            )

        if insight.strip() and insight.strip().lower() not in ("none", "n/a", "no major insight"):
            i_path = self.insights_log_path()
            with i_path.open("a", encoding="utf-8") as f:
                f.write(
                    f"- **[{hhmm}] r/{subreddit} ({relevance_score})** — [{title}]({url})\n"
                    f"  - {insight}\n"
                )

    def opportunities_log_path(self, date_str: str | None = None) -> Path:
        d = date_str or _today_str()
        path = self.opportunities_dir / f"{d}.md"
        if not path.exists():
            path.write_text(
                f"# Comment Opportunities ? {d}\n\n"
                f"Threads worth commenting on, with a suggested comment. Post manually.\n\n",
                encoding="utf-8",
            )
        return path

    def log_opportunity(
        self,
        *,
        subreddit: str,
        title: str,
        url: str,
        score: int,
        num_comments: int,
        age_hours: float | None,
        engagement: float,
        angle: str,
        suggested_comment: str,
    ) -> None:
        """Append a thread + suggested comment to today's opportunities file."""
        hhmm = _now_hhmm()
        age = "?" if age_hours is None else f"{age_hours:.1f}h"
        with self.opportunities_log_path().open("a", encoding="utf-8") as f:
            f.write(
                f"### [{hhmm} UTC] r/{subreddit} ? [{title}]({url})\n"
                f"- **Engagement**: {engagement:.2f} (score {score}, {num_comments} comments, age {age})\n"
                f"- **Angle**: {angle or 'n/a'}\n"
                f"- **Suggested comment**:\n"
                f"```text\n{suggested_comment}\n```\n\n"
            )

    def log_reddit_event(
        self,
        *,
        event_type: str,
        details: str,
        subreddit: str = "",
    ) -> None:
        """Record Reddit HTTP errors, rate limits, or block pages."""
        hhmm = _now_hhmm()
        r_path = self.reddit_log_path()
        sub_label = f" r/{subreddit}" if subreddit else ""
        with r_path.open("a", encoding="utf-8") as f:
            f.write(f"- **[{hhmm} UTC] [{event_type}]{sub_label}**: {details}\n")

    def read_today_logs(self, date_str: str | None = None) -> tuple[str, str]:
        d = date_str or _today_str()
        r_text = self.reddit_log_path(d).read_text(encoding="utf-8")
        i_text = self.insights_log_path(d).read_text(encoding="utf-8")
        return r_text, i_text

    async def generate_daily_summary(
        self, llm: LLMGateway, date_str: str | None = None
    ) -> str:
        """Use the LLM to synthesize today's explorations, insights, and improvement ideas."""
        d = date_str or _today_str()
        r_text, i_text = self.read_today_logs(d)
        combined = f"{r_text[-6000:]}\n\n{i_text[-4000:]}"

        if not llm.has_api_key():
            return "Cannot generate summary: LLM API key is not configured."

        summary = await llm.complete(
            system_prompt=(
                "You are an AI product & Reddit growth analyst. Given today's Reddit browsing "
                "and comment logs, produce a concise, actionable Markdown report with:\n"
                "1. **What the Agent Explored Today** (high-level recap)\n"
                "2. **Market & User Insights** (what people prefer, pain points, pros/cons of AI/SaaS/Agents/Notion/Town AI, where the industry is shifting)\n"
                "3. **New Subreddits or Topics to Explore Next** (specific recommendations)\n"
                "4. **Best Comment Opportunities** (which threads gained the most engagement and why they are worth a reply)"
            ),
            user_prompt=f"Today's logs ({d}):\n\n{combined}",
            tier="draft",
            temperature=0.4,
            max_tokens=4000,
        )
        out_path = self.summaries_dir / f"{d}-summary.md"
        out_path.write_text(summary, encoding="utf-8")
        return summary
