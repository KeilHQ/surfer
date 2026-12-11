"""Parallel, read-only Reddit research sessions: scan feeds, rank by engagement, suggest comments."""

from __future__ import annotations

import asyncio
import logging
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger

from src.agent.drafter import analyze_thread, draft_comment, revise_draft
from src.agent.quality_gate import evaluate_draft
from src.agent.triage import TriageDecision, triage_post
from src.browser.actions import (
    FeedPost,
    RedditBlocked,
    browse_feed,
    drain_reddit_errors,
    read_thread,
)
from src.browser.cdp import CDPTab
from src.browser.session import ChromeController
from src.config import (
    LLMGateway,
    PersonaConfig,
    Settings,
    SubredditRule,
    load_persona,
    load_subreddits,
)
from src.memory.db import Database
from src.memory.tracker import DailyTracker
from src.memory.vector_store import VectorMemory

logger = logging.getLogger(__name__)

LLM_CONCURRENCY = 3  # simultaneous LLM calls across all sessions
MAX_CONSECUTIVE_BLOCKS = 3  # a session stops after this many block/429 pages in a row
BLOCK_BACKOFF_SEC = (45, 90)


@dataclass
class SessionState:
    """Live status of one parallel surfing session (one Chrome window)."""

    name: str
    subreddits: list[str]
    step: str = "Starting..."
    status: str = "running"  # running | done | stopped | failed
    feeds_scanned: int = 0
    posts_scanned: int = 0
    threads_read: int = 0
    opportunities: int = 0
    consecutive_blocks: int = 0
    errors: list[str] = field(default_factory=list)


class AgentSessionRunner:
    """Runs N parallel research sessions and records comment opportunities for manual posting."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        vector_memory: VectorMemory,
        llm: LLMGateway,
    ) -> None:
        self.settings = settings
        self.db = db
        self.vector_memory = vector_memory
        self.llm = llm
        self.tracker = DailyTracker()
        self.scheduler = AsyncIOScheduler(timezone=timezone.utc)
        self.chrome: ChromeController | None = None
        self.sessions: dict[str, SessionState] = {}
        self.current_step: str = "Idle"
        self.workflow_events: list[str] = []
        self.last_run_summary: str = "Not run yet."
        self._run_lock = asyncio.Lock()
        self._is_running = False
        self._stop_requested = False
        self._surf_task: asyncio.Task[str] | None = None
        self._llm_sem = asyncio.Semaphore(LLM_CONCURRENCY)

    # ------------------------------------------------------------------ status
    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def is_browser_open(self) -> bool:
        return self.chrome is not None

    def set_step(self, message: str, state: SessionState | None = None) -> None:
        """Record a live workflow step for the dashboard and the log file."""
        ts = datetime.now().strftime("%H:%M:%S")
        label = state.name if state else "main"
        if state:
            state.step = message
        self.current_step = message
        self.workflow_events.insert(0, f"[{ts}] [{label}] {message}")
        del self.workflow_events[60:]
        logger.info("WORKFLOW [%s]: %s", label, message)

    # ------------------------------------------------------------------ browser
    async def ensure_browser(self) -> ChromeController:
        """Return a live Chrome, relaunching it if it was closed or crashed."""
        if self.chrome is not None and not await self.chrome.is_alive():
            logger.warning("Chrome is no longer running; relaunching.")
            await self.close_browser()
        if self.chrome is None:
            self.set_step("Launching local Chrome...")
            chrome = ChromeController(self.settings)
            try:
                await chrome.start()
            except Exception:
                logger.exception("Chrome failed to start")
                await chrome.stop()
                raise
            self.chrome = chrome
        return self.chrome

    async def close_browser(self) -> None:
        """Close Chrome if it is open."""
        chrome, self.chrome = self.chrome, None
        if chrome is not None:
            try:
                await asyncio.wait_for(chrome.stop(), timeout=10.0)
            except Exception as exc:
                logger.debug("Chrome close finished with: %s", exc)

    async def open_login_browser(self) -> str:
        """Open Chrome on Reddit's login page so the user can sign in (profile persists)."""
        if self._run_lock.locked():
            return "A surfing run is in progress; stop it first."
        try:
            chrome = await self.ensure_browser()
            tab = await chrome.new_tab("login", url="https://www.reddit.com/login/")
            logger.info("Login window opened (tab %s)", tab.target_id)
        except Exception as exc:
            logger.exception("Opening login browser failed: %s", exc)
            self.last_run_summary = f"Could not open Chrome: {exc}"
            return self.last_run_summary
        self.last_run_summary = "Chrome opened on reddit.com/login. Sign in, then click 'Start Surfing'."
        return self.last_run_summary

    # ------------------------------------------------------------------ control
    def start_background_surf(self, *, force: bool = True, continuous: bool = True) -> bool:
        """Launch surfing as a tracked background task. Returns False if already running."""
        if self._is_running or (self._surf_task is not None and not self._surf_task.done()):
            return False
        self._surf_task = asyncio.create_task(self.run_session(force=force, continuous=continuous))
        return True

    async def stop_now(self) -> str:
        """Cancel all running sessions and wait for a clean shutdown."""
        self._stop_requested = True
        task = self._surf_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._is_running = False
        self.last_run_summary = "Surfing stopped by user."
        logger.info(self.last_run_summary)
        return self.last_run_summary

    def start_scheduler(self) -> None:
        if not self.settings.scheduler_enabled:
            logger.info("Scheduler disabled via SCHEDULER_ENABLED=false.")
            return
        self.scheduler.start()
        self._schedule_next_session(initial=True)

    def stop_scheduler(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)

    def _schedule_next_session(self, *, initial: bool = False) -> None:
        if initial:
            delay_seconds = random.randint(20, 90)
        else:
            min_sec = self.settings.min_session_interval_minutes * 60
            max_sec = max(min_sec + 60, self.settings.max_session_interval_minutes * 60)
            delay_seconds = random.randint(min_sec, max_sec)
        run_at = datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
        logger.info("Next research run scheduled at %s (in %ds)", run_at.isoformat(), delay_seconds)
        self.scheduler.add_job(
            self._scheduled_job,
            trigger=DateTrigger(run_date=run_at),
            id="next_reddit_session",
            replace_existing=True,
        )

    async def _scheduled_job(self) -> None:
        try:
            await self.run_session(force=False, continuous=False)
        except Exception:
            logger.exception("Scheduled run crashed")
        finally:
            if self.settings.scheduler_enabled and self.scheduler.running:
                self._schedule_next_session(initial=False)

    # ------------------------------------------------------------------ run
    async def run_session(self, *, force: bool = False, continuous: bool = False) -> str:
        """Run parallel research sessions over the enabled subreddits."""
        if self._run_lock.locked():
            return "Session already in progress."

        async with self._run_lock:
            self._is_running = True
            self._stop_requested = False
            run_id = uuid.uuid4().hex[:8]
            try:
                if not self.llm.has_api_key():
                    msg = "Skipped run: LLM API key is not configured in .env."
                    logger.warning(msg)
                    self.last_run_summary = msg
                    return msg

                persona = load_persona(self.settings.persona_path)
                enabled = [s for s in load_subreddits(self.settings.subreddits_path).subreddits if s.enabled]
                if not enabled:
                    msg = "Skipped run: no enabled subreddits in config/subreddits.yaml."
                    self.last_run_summary = msg
                    return msg

                eligible = [
                    s
                    for s in enabled
                    if force or not await self.db.is_subreddit_on_cooldown(s.name, s.cooldown_hours)
                ]
                if not eligible:
                    msg = "All enabled subreddits are currently on cooldown."
                    logger.info(msg)
                    self.last_run_summary = msg
                    return msg

                random.shuffle(eligible)
                n_workers = max(1, min(self.settings.parallel_sessions, len(eligible)))
                chrome = await self.ensure_browser()
                logger.info(
                    "Run %s starting: %d subreddits across %d parallel sessions (force=%s continuous=%s)",
                    run_id, len(eligible), n_workers, force, continuous,
                )

                self.sessions = {}
                tasks: list[asyncio.Task[None]] = []
                for i in range(n_workers):
                    subs = eligible[i::n_workers]
                    state = SessionState(name=f"S{i + 1}", subreddits=[s.name for s in subs])
                    self.sessions[state.name] = state
                    tasks.append(
                        asyncio.create_task(
                            self._worker(chrome, state, subs, run_id, persona, continuous)
                        )
                    )

                try:
                    results = await asyncio.gather(*tasks, return_exceptions=True)
                except asyncio.CancelledError:
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise
                for state, res in zip(self.sessions.values(), results):
                    if isinstance(res, BaseException) and not isinstance(res, asyncio.CancelledError):
                        state.status = "failed"
                        logger.error("Session %s failed: %r", state.name, res, exc_info=res)
                        await self.db.log_action(
                            session_id=run_id, action_type="error", details=f"{state.name}: {res}"[:500]
                        )

                msg = self._summary(run_id, "stopped by user" if self._stop_requested else "complete")
                logger.info(msg)
                self.last_run_summary = msg
                return msg
            except asyncio.CancelledError:
                msg = self._summary(run_id, "stopped by user")
                logger.info(msg)
                self.last_run_summary = msg
                raise
            except Exception as exc:
                logger.exception("Run %s failed: %s", run_id, exc)
                await self.db.log_action(session_id=run_id, action_type="error", details=str(exc)[:500])
                self.last_run_summary = f"Run {run_id} error: {exc}"
                return self.last_run_summary
            finally:
                self._is_running = False
                self._stop_requested = False

    def _summary(self, run_id: str, outcome: str) -> str:
        sts = list(self.sessions.values())
        return (
            f"Run {run_id} {outcome} ({len(sts)} sessions: feeds={sum(s.feeds_scanned for s in sts)}, "
            f"posts_scanned={sum(s.posts_scanned for s in sts)}, threads_read={sum(s.threads_read for s in sts)}, "
            f"opportunities={sum(s.opportunities for s in sts)})."
        )

    # ------------------------------------------------------------------ worker
    async def _worker(
        self,
        chrome: ChromeController,
        state: SessionState,
        subs: list[SubredditRule],
        run_id: str,
        persona: PersonaConfig,
        continuous: bool,
    ) -> None:
        """One session: owns a Chrome window and loops over its subreddits."""
        tab = await chrome.new_tab(state.name)
        cycle = 0
        try:
            while not self._stop_requested:
                for sub_rule in subs:
                    if self._stop_requested:
                        break
                    sorts = [sub_rule.sort, "rising", "new"]
                    sort = sorts[cycle % len(sorts)] if continuous else sub_rule.sort
                    try:
                        await self._scan_feed(tab, state, sub_rule, sort, run_id, persona)
                        state.consecutive_blocks = 0
                    except RedditBlocked as exc:
                        state.consecutive_blocks += 1
                        await self._log_reddit_error(run_id, sub_rule.name, str(exc))
                        if state.consecutive_blocks >= MAX_CONSECUTIVE_BLOCKS:
                            state.status = "failed"
                            self.set_step(
                                f"Stopping: Reddit blocked this session {state.consecutive_blocks}x in a row.", state
                            )
                            return
                        wait = random.randint(*BLOCK_BACKOFF_SEC)
                        self.set_step(f"Blocked/rate-limited; backing off {wait}s...", state)
                        await asyncio.sleep(wait)
                cycle += 1
                if not continuous:
                    break
                self.set_step(f"Cycle {cycle} done; waiting {self.settings.continuous_cycle_delay_sec}s...", state)
                await asyncio.sleep(self.settings.continuous_cycle_delay_sec)
            state.status = "stopped" if self._stop_requested else "done"
            self.set_step("Finished.", state)
        except asyncio.CancelledError:
            state.status = "stopped"
            raise
        finally:
            await chrome.close_tab(tab)

    async def _log_reddit_error(self, run_id: str, subreddit: str, details: str) -> None:
        logger.warning("Reddit error in r/%s: %s", subreddit, details)
        await self.db.log_action(
            session_id=run_id, action_type="reddit_error", subreddit=subreddit, details=details[:500]
        )
        self.tracker.log_reddit_event(event_type="reddit_error", details=details[:500], subreddit=subreddit)

    async def _flush_page_errors(self, tab: CDPTab, run_id: str, subreddit: str) -> None:
        for err in await drain_reddit_errors(tab):
            await self._log_reddit_error(
                run_id, subreddit, f"HTTP {err.get('status')} on {err.get('url')}: {err.get('error')}"
            )

    async def _triage(
        self, post: FeedPost, rule: SubredditRule, persona: PersonaConfig
    ) -> TriageDecision | None:
        async with self._llm_sem:
            try:
                return await triage_post(
                    post=post,
                    subreddit_rule=rule,
                    persona=persona,
                    llm=self.llm,
                    target_skip_rate=self.settings.target_skip_rate,
                )
            except Exception:
                logger.exception("Triage failed for %s", post.post_id)
                return None

    async def _scan_feed(
        self,
        tab: CDPTab,
        state: SessionState,
        rule: SubredditRule,
        sort: str,
        run_id: str,
        persona: PersonaConfig,
    ) -> None:
        """Scan one feed, rank unseen posts by engagement, deep-read the best, record opportunities."""
        self.set_step(f"Scanning r/{rule.name}/{sort}", state)
        await self.db.log_action(
            session_id=run_id, action_type="browse", subreddit=rule.name, details=f"{state.name} sort={sort}"
        )
        posts = await browse_feed(
            tab,
            subreddit=rule.name,
            sort=sort,
            max_posts=rule.max_posts_to_scan,
            pace=self.settings.pace_scale,
        )
        await self._flush_page_errors(tab, run_id, rule.name)
        await self.db.touch_subreddit(rule.name)
        state.feeds_scanned += 1

        candidates: list[FeedPost] = []
        for post in posts:
            if not post.post_id or await self.db.has_seen_post(post.post_id):
                continue
            state.posts_scanned += 1
            if post.score < rule.min_post_score:
                continue
            if post.age_hours is not None and post.age_hours > rule.max_post_age_hours:
                continue
            if post.engagement < self.settings.min_engagement_score:
                continue
            candidates.append(post)
        candidates.sort(key=lambda p: p.engagement, reverse=True)
        candidates = candidates[: self.settings.max_candidates_per_feed]
        logger.info(
            "[%s] r/%s/%s: %d posts, %d candidates after engagement filter %s",
            state.name, rule.name, sort, len(posts), len(candidates),
            [(p.post_id, p.engagement) for p in candidates],
        )
        if not candidates:
            return

        self.set_step(f"Triaging {len(candidates)} high-engagement posts in r/{rule.name}", state)
        decisions = await asyncio.gather(*(self._triage(p, rule, persona) for p in candidates))

        for post, decision in zip(candidates, decisions):
            if self._stop_requested:
                return
            if decision is None:
                continue  # LLM failure: leave unseen so it is retried next round
            if decision.decision != "ENGAGE":
                await self._record_post(run_id, rule.name, post, "SKIP", decision.reason)
                continue
            await self._deep_read(tab, state, rule, post, decision, run_id, persona)
            await self._flush_page_errors(tab, run_id, rule.name)

    async def _record_post(
        self, run_id: str, subreddit: str, post: FeedPost, decision: str, reason: str
    ) -> None:
        await self.db.mark_post_seen(
            post_id=post.post_id,
            subreddit=subreddit,
            title=post.title,
            url=post.url,
            decision=decision,
            reason=reason,
        )
        await self.db.log_action(
            session_id=run_id,
            action_type=f"triage_{decision.lower()}",
            subreddit=subreddit,
            post_id=post.post_id,
            details=f"{post.title[:70]} | eng={post.engagement} score={post.score} comments={post.num_comments} | {reason}"[:500],
        )

    async def _deep_read(
        self,
        tab: CDPTab,
        state: SessionState,
        rule: SubredditRule,
        post: FeedPost,
        decision: TriageDecision,
        run_id: str,
        persona: PersonaConfig,
    ) -> None:
        self.set_step(f"Reading r/{rule.name}: {post.title[:55]}", state)
        thread = await read_thread(tab, post=post, subreddit=rule.name, pace=self.settings.pace_scale)
        state.threads_read += 1
        await self.db.log_action(
            session_id=run_id,
            action_type="read",
            subreddit=rule.name,
            post_id=post.post_id,
            details=f"{state.name}: {len(thread.top_comments)} comments read",
        )
        if thread.is_locked_or_removed:
            await self._record_post(run_id, rule.name, post, "SKIP", "Thread locked/removed/archived.")
            return

        try:
            async with self._llm_sem:
                analysis = await analyze_thread(thread=thread, persona=persona, llm=self.llm)
            self.tracker.log_thread_exploration(
                subreddit=rule.name,
                title=post.title,
                url=post.url,
                op_intent=analysis.op_intent,
                topic_summary=analysis.topic_summary,
                insight=analysis.insight,
                relevance_score=analysis.relevance,
            )

            worth = (
                analysis.worth_commenting
                and analysis.relevance != "low"
                and "comment" in rule.allowed_actions
            )
            if not worth:
                await self._record_post(
                    run_id, rule.name, post, "SKIP",
                    f"Read but not worth commenting (relevance={analysis.relevance}).",
                )
                return

            self.set_step(f"Drafting suggested comment: {post.title[:50]}", state)
            angle = analysis.recommended_angle or decision.angle
            async with self._llm_sem:
                comment = await draft_comment(
                    thread=thread,
                    angle=angle,
                    subreddit_rule=rule,
                    persona=persona,
                    llm=self.llm,
                    vector_memory=self.vector_memory,
                    analysis=analysis,
                )
            gate = evaluate_draft(
                draft_text=comment,
                persona=persona,
                vector_memory=self.vector_memory,
                similarity_threshold=self.settings.similarity_threshold,
            )
            if comment.strip() and not gate.passed and gate.reasons:
                async with self._llm_sem:
                    comment = await revise_draft(
                        draft_text=comment, reasons=gate.reasons, persona=persona, llm=self.llm
                    )
                gate = evaluate_draft(
                    draft_text=comment,
                    persona=persona,
                    vector_memory=self.vector_memory,
                    similarity_threshold=self.settings.similarity_threshold,
                )
            if not comment.strip():
                msg = "LLM returned an empty comment draft; not recorded (will retry next scan)."
                logger.error("r/%s %s: %s", rule.name, post.post_id, msg)
                await self.db.log_action(
                    session_id=run_id, action_type="draft_empty", subreddit=rule.name,
                    post_id=post.post_id, details=msg,
                )
                return
        except Exception as exc:
            logger.exception("Analysis/drafting failed for %s", post.post_id)
            await self.db.log_action(
                session_id=run_id, action_type="error", subreddit=rule.name,
                post_id=post.post_id, details=f"analysis/draft failed: {exc}"[:500],
            )
            return

        notes = "PASSED" if gate.passed else f"Quality gate flagged: {'; '.join(gate.reasons)}"
        opp_id = await self.db.create_opportunity(
            post_id=post.post_id,
            subreddit=rule.name,
            title=post.title,
            url=post.url,
            author=post.author,
            score=post.score,
            num_comments=post.num_comments,
            age_hours=post.age_hours,
            engagement=post.engagement,
            op_intent=analysis.op_intent,
            topic_summary=analysis.topic_summary,
            insight=analysis.insight,
            angle=angle,
            relevance=analysis.relevance,
            suggested_comment=comment,
            quality_notes=notes,
            similarity_score=gate.similarity_score,
        )
        self.vector_memory.add_comment(
            f"opp_{opp_id}", comment, {"subreddit": rule.name, "post_id": post.post_id}
        )
        self.tracker.log_opportunity(
            subreddit=rule.name,
            title=post.title,
            url=post.url,
            score=post.score,
            num_comments=post.num_comments,
            age_hours=post.age_hours,
            engagement=post.engagement,
            angle=angle,
            suggested_comment=comment,
        )
        await self._record_post(run_id, rule.name, post, "ENGAGE", decision.reason)
        await self.db.log_action(
            session_id=run_id,
            action_type="opportunity_found",
            subreddit=rule.name,
            post_id=post.post_id,
            details=f"Opportunity #{opp_id} (eng={post.engagement}): {post.title[:70]}",
        )
        state.opportunities += 1
        self.set_step(f"Opportunity #{opp_id} saved from r/{rule.name}", state)
