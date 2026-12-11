"""FastAPI dashboard: live surfing status and the ranked list of threads + suggested comments."""

from __future__ import annotations

import html
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse

from src.config import Settings
from src.memory.db import Database
from src.memory.vector_store import VectorMemory
from src.scheduler.runner import AgentSessionRunner

logger = logging.getLogger(__name__)

STATUSES = ("new", "posted", "dismissed", "all")
STATUS_COLORS = {"new": "#38bdf8", "posted": "#10b981", "dismissed": "#6b7280"}


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _age(age_hours: float | None) -> str:
    if age_hours is None:
        return "?"
    return f"{age_hours * 60:.0f}m" if age_hours < 1 else f"{age_hours:.1f}h"


def _markdown_export(opps: list[dict[str, Any]]) -> str:
    lines = [
        f"# Comment opportunities ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})",
        "",
        "Ranked by engagement. Post manually.",
        "",
    ]
    for i, o in enumerate(opps, 1):
        lines += [
            f"## {i}. r/{o['subreddit']} — {o['title']}",
            f"- Thread: {o['url']}",
            f"- Engagement: {o['engagement']:.2f} (score {o['score']}, {o['num_comments']} comments, age {_age(o['age_hours'])})",
            f"- Angle: {o['angle'] or 'n/a'}",
            "",
            "Suggested comment:",
            "",
            *[f"> {ln}" if ln.strip() else ">" for ln in o["suggested_comment"].splitlines()],
            "",
        ]
    return "\n".join(lines)


def create_approval_app(
    *,
    settings: Settings,
    db: Database,
    vector_memory: VectorMemory,
    runner: AgentSessionRunner,
) -> FastAPI:
    app = FastAPI(title="Reddit Research Agent", version="0.2.0")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "scheduler_running": runner.scheduler.running,
            "session_active": runner.is_running,
            "browser_open": runner.is_browser_open,
            "parallel_sessions": settings.parallel_sessions,
        }

    @app.get("/api/live", response_class=HTMLResponse)
    async def live_workflow() -> HTMLResponse:
        stats = await db.get_stats()
        pill = (
            "<span style='background:#10b981;color:#052e16;padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.75rem;'>RUNNING</span>"
            if runner.is_running
            else "<span style='background:#475569;color:#e2e8f0;padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.75rem;'>IDLE</span>"
        )
        sessions_rows = "".join(
            f"<tr><td style='padding:4px 8px;'>{_esc(s.name)}</td>"
            f"<td style='padding:4px 8px;'>{_esc(s.status)}</td>"
            f"<td style='padding:4px 8px;color:#94a3b8;'>{_esc(', '.join(s.subreddits))}</td>"
            f"<td style='padding:4px 8px;'>{s.feeds_scanned} / {s.posts_scanned} / {s.threads_read} / <b>{s.opportunities}</b></td>"
            f"<td style='padding:4px 8px;color:#38bdf8;'>{_esc(s.step)}</td></tr>"
            for s in runner.sessions.values()
        ) or "<tr><td colspan='5' style='padding:6px 8px;color:#64748b;'>No sessions yet.</td></tr>"
        events_html = "".join(
            f"<div style='font-family:monospace;font-size:0.8rem;color:#cbd5e1;padding:1px 0;'>{_esc(ev)}</div>"
            for ev in runner.workflow_events[:15]
        ) or "<div style='color:#64748b;font-size:0.85rem;'>Waiting to start...</div>"
        return HTMLResponse(
            content=f"""
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
              <div>{pill} <strong style="margin-left:8px;">Parallel sessions:</strong> {len(runner.sessions) or settings.parallel_sessions}</div>
              <div style="font-size:0.82rem;color:#94a3b8;">
                Feeds: <b>{stats['feeds_scanned']}</b> | Posts seen: <b>{stats['posts_seen']}</b> | Read: <b>{stats['threads_read']}</b> | Opportunities: <b>{stats['opps_new']}</b> | Errors: <b style="color:#fca5a5;">{stats['reddit_errors']}</b>
              </div>
            </div>
            <table style="width:100%;border-collapse:collapse;font-size:0.82rem;margin-bottom:8px;">
              <thead><tr style="text-align:left;color:#94a3b8;"><th style="padding:4px 8px;">Session</th><th style="padding:4px 8px;">Status</th><th style="padding:4px 8px;">Subreddits</th><th style="padding:4px 8px;">Feeds / Posts / Read / Opps</th><th style="padding:4px 8px;">Current step</th></tr></thead>
              <tbody>{sessions_rows}</tbody>
            </table>
            <div style="background:#0f172a;border:1px solid #334155;border-radius:6px;padding:10px;max-height:170px;overflow-y:auto;">{events_html}</div>
            """
        )

    @app.get("/", response_class=HTMLResponse)
    async def dashboard(status: str = "new") -> HTMLResponse:
        if status not in STATUSES:
            status = "new"
        opps = await db.list_opportunities(status=None if status == "all" else status, limit=100)
        stats = await db.get_stats()
        sub_breakdown = await db.get_subreddit_breakdown()
        logs = await db.get_recent_logs(limit=25)

        cards_html = ""
        for o in opps:
            color = STATUS_COLORS.get(o["status"], "#6b7280")
            warn = (
                f"<div style='color:#fbbf24;font-size:0.8rem;margin-top:6px;'>{_esc(o['quality_notes'])}</div>"
                if o["quality_notes"] and o["quality_notes"] != "PASSED"
                else ""
            )
            status_buttons = (
                f"""<button type="submit" formaction="/api/opportunities/{o['id']}/posted" style="background:#10b981;color:#052e16;font-weight:600;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;">Mark posted</button>
                    <button type="submit" formaction="/api/opportunities/{o['id']}/dismissed" style="background:#ef4444;color:#fff;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;">Dismiss</button>"""
                if o["status"] == "new"
                else f"""<button type="submit" formaction="/api/opportunities/{o['id']}/new" style="background:#475569;color:#fff;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;">Move back to New</button>"""
            )
            cards_html += f"""
            <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;margin-bottom:14px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
                <div>
                  <span style="background:#334155;color:#93c5fd;padding:2px 8px;border-radius:999px;font-size:0.8rem;">r/{_esc(o['subreddit'])}</span>
                  <span style="background:{color};color:#0f172a;font-weight:700;padding:2px 8px;border-radius:999px;font-size:0.75rem;margin-left:6px;">{_esc(o['status']).upper()}</span>
                  <span style="color:#f59e0b;font-size:0.85rem;margin-left:8px;font-weight:600;">engagement {o['engagement']:.2f}</span>
                  <span style="color:#94a3b8;font-size:0.8rem;margin-left:8px;">▲{o['score']} · 💬{o['num_comments']} · {_age(o['age_hours'])} old · relevance {_esc(o['relevance'])}</span>
                </div>
                <a href="{_esc(o['url'])}" target="_blank" rel="noopener" style="color:#38bdf8;font-size:0.85rem;text-decoration:none;">Open thread ↗</a>
              </div>
              <h3 style="margin:10px 0 6px 0;font-size:1.05rem;">{_esc(o['title'])}</h3>
              <div style="color:#94a3b8;font-size:0.85rem;"><b>OP wants:</b> {_esc(o['topic_summary'])}</div>
              <div style="color:#94a3b8;font-size:0.85rem;margin-top:2px;"><b>Angle:</b> {_esc(o['angle'])}</div>
              {warn}
              <form method="post" action="/api/opportunities/{o['id']}/edit" style="margin-top:10px;">
                <textarea name="suggested_comment" rows="5" style="width:100%;padding:10px;border-radius:6px;background:#0f172a;color:#e2e8f0;border:1px solid #334155;font-family:inherit;">{_esc(o['suggested_comment'])}</textarea>
                <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;">
                  <button type="button" onclick="const b=this;navigator.clipboard.writeText(b.closest('form').querySelector('textarea').value).then(()=>{{b.textContent='Copied!';setTimeout(()=>b.textContent='Copy comment',1500)}})" style="background:#38bdf8;color:#082f49;font-weight:600;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;">Copy comment</button>
                  <button type="submit" style="background:#334155;color:#fff;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;">Save edit</button>
                  {status_buttons}
                </div>
              </form>
            </div>
            """
        if not cards_html:
            cards_html = "<p style='color:#94a3b8;'>No opportunities in this view yet. Start surfing to find some.</p>"

        logs_rows = "".join(
            f"<tr><td style='padding:6px;border-bottom:1px solid #334155;'>{_esc(l['created_at'][:19])}</td>"
            f"<td style='padding:6px;border-bottom:1px solid #334155;'>{_esc(l['action_type'])}</td>"
            f"<td style='padding:6px;border-bottom:1px solid #334155;'>{_esc(l['subreddit'])}</td>"
            f"<td style='padding:6px;border-bottom:1px solid #334155;'>{_esc(l['details'])}</td></tr>"
            for l in logs
        )
        sub_rows = (
            "".join(
                f"<tr><td style='padding:6px 8px;border-bottom:1px solid #334155;'>r/{_esc(s['subreddit'])}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #334155;'>{s['posts_seen']}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #334155;'>{s['threads_read']}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #334155;'>{s['opportunities']}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #334155;'>{_esc(s['last_visited_at'][:19])}</td></tr>"
                for s in sub_breakdown
            )
            or "<tr><td colspan='5' style='padding:8px;color:#94a3b8;'>No communities visited yet.</td></tr>"
        )

        def tab(name: str, label: str) -> str:
            bg = "#334155" if status == name else "#1e293b"
            return f'<a href="/?status={name}" style="color:#e2e8f0;text-decoration:none;padding:6px 12px;border-radius:6px;background:{bg};">{label}</a>'

        def stat_card(label: str, value: Any, sub: str = "") -> str:
            return (
                f"<div style='background:#1e293b;padding:12px;border-radius:8px;border:1px solid #334155;'>"
                f"<div style='color:#94a3b8;font-size:0.8rem;'>{label}</div>"
                f"<div style='font-size:1.4rem;font-weight:700;'>{value}</div>"
                f"<div style='color:#64748b;font-size:0.75rem;'>{sub}</div></div>"
            )

        btn = "border:none;padding:8px 14px;border-radius:6px;cursor:pointer;font-weight:600;"
        page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Reddit Research Agent</title>
  <script src="https://unpkg.com/htmx.org@2.0.3"></script>
</head>
<body style="margin:0;background:#0f172a;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;line-height:1.5;">
  <div style="max-width:1000px;margin:0 auto;padding:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:20px;">
      <div>
        <h1 style="margin:0;font-size:1.5rem;">Reddit Research Agent</h1>
        <div style="color:#94a3b8;font-size:0.9rem;">Last run: {_esc(runner.last_run_summary)}</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <form method="post" action="/api/browser/login"><button type="submit" style="background:#f59e0b;color:#451a03;{btn}">1. Open Chrome &amp; Login</button></form>
        <form method="post" action="/api/session/run"><button type="submit" style="background:#38bdf8;color:#082f49;{btn}">{'Surfing...' if runner.is_running else f'2. Start Surfing ({settings.parallel_sessions} sessions)'}</button></form>
        {'<form method="post" action="/api/session/stop"><button type="submit" style="background:#ef4444;color:#fff;' + btn + '">Stop Surfing</button></form>' if runner.is_running else ''}
        {'<form method="post" action="/api/browser/close"><button type="submit" style="background:#475569;color:#e2e8f0;border:none;padding:8px 12px;border-radius:6px;cursor:pointer;">Close Chrome</button></form>' if runner.is_browser_open else ''}
      </div>
    </div>

    <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px;margin-bottom:18px;">
      <div style="font-size:0.85rem;color:#94a3b8;margin-bottom:6px;font-weight:600;">LIVE SESSIONS (refreshes every 2s)</div>
      <div hx-get="/api/live" hx-trigger="load, every 2s" hx-swap="innerHTML">Loading...</div>
    </div>

    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin-bottom:20px;">
      {stat_card('Feeds Scanned', stats['feeds_scanned'])}
      {stat_card('Posts Seen', stats['posts_seen'], f"{stats['triage_engage']} engage / {stats['triage_skip']} skip")}
      {stat_card('Threads Read', stats['threads_read'])}
      {stat_card('New Opportunities', stats['opps_new'])}
      {stat_card('Posted (manual)', stats['opps_posted'])}
      {stat_card('Vector Memory', vector_memory.count())}
    </div>

    <h2 style="margin:0 0 10px 0;font-size:1.1rem;">Communities Explored ({len(sub_breakdown)})</h2>
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;background:#1e293b;border-radius:8px;overflow:hidden;margin-bottom:20px;">
      <thead><tr style="text-align:left;background:#334155;"><th style="padding:8px;">Subreddit</th><th style="padding:8px;">Posts Seen</th><th style="padding:8px;">Threads Read</th><th style="padding:8px;">Opportunities</th><th style="padding:8px;">Last Visited (UTC)</th></tr></thead>
      <tbody>{sub_rows}</tbody>
    </table>

    <div style="display:flex;gap:10px;margin-bottom:16px;flex-wrap:wrap;align-items:center;">
      {tab('new', 'New')}{tab('posted', 'Posted')}{tab('dismissed', 'Dismissed')}{tab('all', 'All')}
      <a href="/export?status={status}" style="color:#10b981;text-decoration:none;padding:6px 12px;border-radius:6px;background:#1e293b;border:1px solid #334155;">Export list (.md)</a>
      <a href="/insights" style="color:#38bdf8;text-decoration:none;padding:6px 12px;border-radius:6px;background:#1e293b;border:1px solid #334155;">Insights &amp; Summary</a>
    </div>

    {cards_html}

    <h2 style="margin-top:28px;font-size:1.15rem;">Recent Activity</h2>
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;background:#1e293b;border-radius:8px;overflow:hidden;">
      <thead><tr style="text-align:left;background:#334155;"><th style="padding:8px;">Time (UTC)</th><th style="padding:8px;">Action</th><th style="padding:8px;">Subreddit</th><th style="padding:8px;">Details</th></tr></thead>
      <tbody>{logs_rows}</tbody>
    </table>
  </div>
</body>
</html>"""
        return HTMLResponse(content=page)

    @app.get("/export", response_class=PlainTextResponse)
    async def export(status: str = "new") -> PlainTextResponse:
        if status not in STATUSES:
            status = "new"
        opps = await db.list_opportunities(status=None if status == "all" else status, limit=500)
        return PlainTextResponse(
            _markdown_export(opps),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'inline; filename="opportunities-{status}.md"'},
        )

    @app.get("/insights", response_class=HTMLResponse)
    async def insights_page() -> HTMLResponse:
        reddit_log, insights_log = runner.tracker.read_today_logs()
        summary_files = sorted(runner.tracker.summaries_dir.glob("*-summary.md"), reverse=True)
        latest_summary = (
            summary_files[0].read_text(encoding="utf-8")
            if summary_files
            else "No summary generated yet. Click 'Generate AI Summary' above."
        )
        page = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8" /><title>Insights &amp; Summary</title></head>
<body style="margin:0;background:#0f172a;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;line-height:1.5;">
  <div style="max-width:960px;margin:0 auto;padding:24px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
      <a href="/" style="color:#38bdf8;text-decoration:none;">← Back to Dashboard</a>
      <form method="post" action="/api/summary/generate">
        <button type="submit" style="background:#10b981;color:#052e16;border:none;padding:8px 14px;border-radius:6px;cursor:pointer;font-weight:600;">Generate AI Summary</button>
      </form>
    </div>
    <h2>Latest AI Summary</h2>
    <pre style="white-space:pre-wrap;background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155;">{_esc(latest_summary)}</pre>
    <h2>Today's Extracted Insights</h2>
    <pre style="white-space:pre-wrap;background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155;">{_esc(insights_log)}</pre>
    <h2>Today's Activity Log</h2>
    <pre style="white-space:pre-wrap;background:#1e293b;padding:16px;border-radius:8px;border:1px solid #334155;">{_esc(reddit_log)}</pre>
  </div>
</body>
</html>"""
        return HTMLResponse(content=page)

    @app.post("/api/summary/generate")
    async def generate_summary() -> RedirectResponse:
        try:
            await runner.tracker.generate_daily_summary(runner.llm)
        except Exception:
            logger.exception("Summary generation failed")
        return RedirectResponse(url="/insights", status_code=303)

    async def _require(opp_id: int) -> dict[str, Any]:
        opp = await db.get_opportunity(opp_id)
        if not opp:
            raise HTTPException(status_code=404, detail="Opportunity not found")
        return opp

    @app.post("/api/opportunities/{opp_id}/edit")
    async def edit_opportunity(opp_id: int, suggested_comment: str = Form(...)) -> RedirectResponse:
        opp = await _require(opp_id)
        await db.update_opportunity_comment(opp_id, suggested_comment.strip())
        return RedirectResponse(url=f"/?status={opp['status']}", status_code=303)

    @app.post("/api/opportunities/{opp_id}/{new_status}")
    async def set_opportunity_status(opp_id: int, new_status: str) -> RedirectResponse:
        if new_status not in ("new", "posted", "dismissed"):
            raise HTTPException(status_code=400, detail="Invalid status")
        opp = await _require(opp_id)
        await db.update_opportunity_status(opp_id, new_status)
        logger.info("Opportunity #%d: %s -> %s", opp_id, opp["status"], new_status)
        return RedirectResponse(url=f"/?status={opp['status']}", status_code=303)

    @app.post("/api/browser/login")
    async def open_login_browser() -> RedirectResponse:
        await runner.open_login_browser()
        return RedirectResponse(url="/", status_code=303)

    @app.post("/api/browser/close")
    async def close_login_browser() -> RedirectResponse:
        await runner.close_browser()
        return RedirectResponse(url="/", status_code=303)

    @app.post("/api/session/run")
    async def trigger_session() -> RedirectResponse:
        runner.start_background_surf(force=True, continuous=True)
        return RedirectResponse(url="/", status_code=303)

    @app.post("/api/session/stop")
    async def stop_session() -> RedirectResponse:
        await runner.stop_now()
        return RedirectResponse(url="/", status_code=303)

    return app
