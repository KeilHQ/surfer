# Reddit Research Agent

Read-only agent that surfs Reddit in several parallel Chrome windows, ranks posts by engagement,
reads the best threads, and gives you a list of threads with a suggested comment each.
**It never posts, votes, or writes anything on Reddit. You post manually.**

## Quick start

1. Copy `.env.example` to `.env` and set your OpenAI-compatible key and models.
2. Edit `config/persona.yaml` (comment voice) and `config/subreddits.yaml` (communities).
3. Run:
   ```powershell
   uv run python -m src.main
   ```
4. Open `http://127.0.0.1:8420`:
   - **1. Open Chrome & Login**: sign in once; the profile in `data/chrome_profile` persists.
   - **2. Start Surfing**: opens `PARALLEL_SESSIONS` windows and loops until you press Stop.
   - Review **New** opportunities, **Copy comment**, post on Reddit yourself, then **Mark posted** or **Dismiss**.
   - **Export list (.md)** downloads the ranked list of threads and comments.

## How it works

1. Each session owns one Chrome window and a share of the enabled subreddits.
2. A feed scan scrolls the page and reads score, comment count and age of each post.
3. Engagement = `(score + 2 * comments) / (age_hours + 2) ** 1.2` (`src/agent/engagement.py`).
   Posts below `MIN_ENGAGEMENT_SCORE`, the subreddit's `min_post_score`, or older than `max_post_age_hours` are ignored.
4. The top `MAX_CANDIDATES_PER_FEED` posts go through LLM triage, then the thread and top comments are read.
5. The LLM analyses the thread; if it is worth a reply, it drafts a comment that passes the quality gate and is stored as an opportunity.

## Output and logs

- Dashboard and SQLite: `data/agent.db` (opportunities ranked by engagement).
- Daily files: `tracking/opportunities/`, `tracking/reddit/`, `tracking/insights/`.
- Application log: `logs/agent.log` (rotating).

## Notes

- Surfing is fast. If Reddit shows a block or 429 page, a session backs off and stops after 3 blocks in a row.
  Lower `PARALLEL_SESSIONS` or raise `PACE_SCALE` if that happens.
- Chrome runs with visible windows because Reddit blocks headless browsers.
