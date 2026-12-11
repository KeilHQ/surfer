"""Async SQLite persistence for posts seen, comment opportunities, cooldowns, and action logs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiosqlite


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Async SQLite wrapper managing agent state and the opportunities list."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> aiosqlite.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(self.db_path)
            self._conn.row_factory = aiosqlite.Row
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA foreign_keys=ON;")
        return self._conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def init(self) -> None:
        conn = await self.connect()
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS posts_seen (
                post_id TEXT PRIMARY KEY,
                subreddit TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                seen_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS opportunities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id TEXT NOT NULL UNIQUE,
                subreddit TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                author TEXT NOT NULL DEFAULT '',
                score INTEGER NOT NULL DEFAULT 0,
                num_comments INTEGER NOT NULL DEFAULT 0,
                age_hours REAL,
                engagement REAL NOT NULL DEFAULT 0.0,
                op_intent TEXT NOT NULL DEFAULT '',
                topic_summary TEXT NOT NULL DEFAULT '',
                insight TEXT NOT NULL DEFAULT '',
                angle TEXT NOT NULL DEFAULT '',
                relevance TEXT NOT NULL DEFAULT 'medium',
                suggested_comment TEXT NOT NULL DEFAULT '',
                quality_notes TEXT NOT NULL DEFAULT '',
                similarity_score REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'new',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_opps_status ON opportunities(status);
            CREATE INDEX IF NOT EXISTS idx_opps_engagement ON opportunities(engagement);

            CREATE TABLE IF NOT EXISTS action_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                subreddit TEXT NOT NULL DEFAULT '',
                post_id TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS subreddit_cooldowns (
                subreddit TEXT PRIMARY KEY,
                last_visited_at TEXT NOT NULL,
                last_commented_at TEXT
            );
            """
        )
        await conn.commit()

    async def has_seen_post(self, post_id: str) -> bool:
        conn = await self.connect()
        async with conn.execute(
            "SELECT 1 FROM posts_seen WHERE post_id = ? LIMIT 1", (post_id,)
        ) as cur:
            row = await cur.fetchone()
            return row is not None

    async def mark_post_seen(
        self,
        *,
        post_id: str,
        subreddit: str,
        title: str,
        url: str,
        decision: str,
        reason: str = "",
    ) -> None:
        conn = await self.connect()
        await conn.execute(
            """
            INSERT INTO posts_seen (post_id, subreddit, title, url, decision, reason, seen_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(post_id) DO UPDATE SET
                decision = excluded.decision,
                reason = excluded.reason,
                seen_at = excluded.seen_at
            """,
            (post_id, subreddit, title, url, decision, reason, _utc_now()),
        )
        await conn.commit()

    async def get_subreddit_cooldown(self, subreddit: str) -> dict[str, Any] | None:
        conn = await self.connect()
        async with conn.execute(
            "SELECT * FROM subreddit_cooldowns WHERE subreddit = ?", (subreddit,)
        ) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def is_subreddit_on_cooldown(self, subreddit: str, cooldown_hours: int) -> bool:
        record = await self.get_subreddit_cooldown(subreddit)
        if not record:
            return False
        last_visited = datetime.fromisoformat(record["last_visited_at"])
        return datetime.now(timezone.utc) - last_visited < timedelta(hours=cooldown_hours)

    async def touch_subreddit(self, subreddit: str, commented: bool = False) -> None:
        conn = await self.connect()
        now = _utc_now()
        if commented:
            await conn.execute(
                """
                INSERT INTO subreddit_cooldowns (subreddit, last_visited_at, last_commented_at)
                VALUES (?, ?, ?)
                ON CONFLICT(subreddit) DO UPDATE SET
                    last_visited_at = excluded.last_visited_at,
                    last_commented_at = excluded.last_commented_at
                """,
                (subreddit, now, now),
            )
        else:
            await conn.execute(
                """
                INSERT INTO subreddit_cooldowns (subreddit, last_visited_at, last_commented_at)
                VALUES (?, ?, NULL)
                ON CONFLICT(subreddit) DO UPDATE SET
                    last_visited_at = excluded.last_visited_at
                """,
                (subreddit, now),
            )
        await conn.commit()

    async def create_opportunity(
        self,
        *,
        post_id: str,
        subreddit: str,
        title: str,
        url: str,
        author: str = "",
        score: int = 0,
        num_comments: int = 0,
        age_hours: float | None = None,
        engagement: float = 0.0,
        op_intent: str = "",
        topic_summary: str = "",
        insight: str = "",
        angle: str = "",
        relevance: str = "medium",
        suggested_comment: str = "",
        quality_notes: str = "",
        similarity_score: float = 0.0,
    ) -> int:
        """Insert a thread worth commenting on. Returns the id (existing id if post already stored)."""
        conn = await self.connect()
        now = _utc_now()
        await conn.execute(
            """
            INSERT OR IGNORE INTO opportunities (
                post_id, subreddit, title, url, author, score, num_comments, age_hours, engagement,
                op_intent, topic_summary, insight, angle, relevance, suggested_comment,
                quality_notes, similarity_score, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, ?)
            """,
            (
                post_id, subreddit, title, url, author, score, num_comments, age_hours, engagement,
                op_intent, topic_summary, insight, angle, relevance, suggested_comment,
                quality_notes, similarity_score, now, now,
            ),
        )
        await conn.commit()
        async with conn.execute("SELECT id FROM opportunities WHERE post_id = ?", (post_id,)) as cur:
            row = await cur.fetchone()
            return int(row["id"])

    async def get_opportunity(self, opp_id: int) -> dict[str, Any] | None:
        conn = await self.connect()
        async with conn.execute("SELECT * FROM opportunities WHERE id = ?", (opp_id,)) as cur:
            row = await cur.fetchone()
            return dict(row) if row else None

    async def list_opportunities(
        self, status: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        """Opportunities ranked by engagement (highest first)."""
        conn = await self.connect()
        if status:
            sql = "SELECT * FROM opportunities WHERE status = ? ORDER BY engagement DESC, id DESC LIMIT ?"
            params: tuple[Any, ...] = (status, limit)
        else:
            sql = "SELECT * FROM opportunities ORDER BY engagement DESC, id DESC LIMIT ?"
            params = (limit,)
        async with conn.execute(sql, params) as cur:
            return [dict(r) for r in await cur.fetchall()]

    async def update_opportunity_comment(self, opp_id: int, suggested_comment: str) -> None:
        conn = await self.connect()
        await conn.execute(
            "UPDATE opportunities SET suggested_comment = ?, updated_at = ? WHERE id = ?",
            (suggested_comment, _utc_now(), opp_id),
        )
        await conn.commit()

    async def update_opportunity_status(self, opp_id: int, status: str) -> None:
        conn = await self.connect()
        await conn.execute(
            "UPDATE opportunities SET status = ?, updated_at = ? WHERE id = ?",
            (status, _utc_now(), opp_id),
        )
        await conn.commit()

    async def log_action(
        self,
        *,
        session_id: str,
        action_type: str,
        subreddit: str = "",
        post_id: str = "",
        details: str = "",
    ) -> None:
        conn = await self.connect()
        await conn.execute(
            """
            INSERT INTO action_logs (session_id, action_type, subreddit, post_id, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, action_type, subreddit, post_id, details, _utc_now()),
        )
        await conn.commit()

    async def get_recent_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = await self.connect()
        async with conn.execute(
            "SELECT * FROM action_logs ORDER BY id DESC LIMIT ?", (limit,)
        ) as cur:
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def get_stats(self) -> dict[str, Any]:
        conn = await self.connect()
        stats: dict[str, Any] = {}
        async with conn.execute("SELECT COUNT(*) AS c FROM posts_seen") as cur:
            stats["posts_seen"] = int((await cur.fetchone())["c"])
        async with conn.execute(
            "SELECT decision, COUNT(*) AS c FROM posts_seen GROUP BY decision"
        ) as cur:
            dec_counts = {r["decision"]: int(r["c"]) for r in await cur.fetchall()}
        stats["triage_engage"] = dec_counts.get("ENGAGE", 0)
        stats["triage_skip"] = dec_counts.get("SKIP", 0)

        async with conn.execute(
            "SELECT status, COUNT(*) AS c FROM opportunities GROUP BY status"
        ) as cur:
            counts = {r["status"]: int(r["c"]) for r in await cur.fetchall()}
        stats["opps_new"] = counts.get("new", 0)
        stats["opps_posted"] = counts.get("posted", 0)
        stats["opps_dismissed"] = counts.get("dismissed", 0)

        async with conn.execute(
            "SELECT action_type, COUNT(*) AS c FROM action_logs GROUP BY action_type"
        ) as cur:
            act_counts = {r["action_type"]: int(r["c"]) for r in await cur.fetchall()}
        stats["threads_read"] = act_counts.get("read", 0)
        stats["feeds_scanned"] = act_counts.get("browse", 0)
        stats["reddit_errors"] = act_counts.get("reddit_error", 0)
        return stats

    async def get_subreddit_breakdown(self) -> list[dict[str, Any]]:
        """Per-subreddit counts of posts seen, threads read, and opportunities found."""
        conn = await self.connect()
        rows: dict[str, dict[str, Any]] = {}

        def _ensure(sub: str) -> dict[str, Any]:
            if sub not in rows:
                rows[sub] = {
                    "subreddit": sub,
                    "posts_seen": 0,
                    "threads_read": 0,
                    "opportunities": 0,
                    "last_visited_at": "",
                }
            return rows[sub]

        async with conn.execute(
            "SELECT subreddit, COUNT(*) AS c FROM posts_seen GROUP BY subreddit"
        ) as cur:
            for r in await cur.fetchall():
                _ensure(r["subreddit"])["posts_seen"] = int(r["c"])

        async with conn.execute(
            """
            SELECT subreddit, COUNT(*) AS c FROM action_logs
            WHERE subreddit != '' AND action_type = 'read' GROUP BY subreddit
            """
        ) as cur:
            for r in await cur.fetchall():
                _ensure(r["subreddit"])["threads_read"] = int(r["c"])

        async with conn.execute(
            "SELECT subreddit, COUNT(*) AS c FROM opportunities GROUP BY subreddit"
        ) as cur:
            for r in await cur.fetchall():
                _ensure(r["subreddit"])["opportunities"] = int(r["c"])

        async with conn.execute(
            "SELECT subreddit, last_visited_at FROM subreddit_cooldowns"
        ) as cur:
            for r in await cur.fetchall():
                _ensure(r["subreddit"])["last_visited_at"] = r["last_visited_at"] or ""

        return sorted(
            rows.values(),
            key=lambda x: (x["opportunities"], x["threads_read"], x["posts_seen"]),
            reverse=True,
        )
