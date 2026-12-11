"""Read-only Reddit browsing actions (feed scan + thread read) driven over CDP, one tab per session."""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any

from pydantic import BaseModel, Field

from src.agent.engagement import engagement_score, parse_age_hours
from src.browser.cdp import CDPTab

logger = logging.getLogger(__name__)


class RedditBlocked(RuntimeError):
    """Reddit served a block / rate-limit page instead of content."""


class FeedPost(BaseModel):
    post_id: str = Field(description="Reddit post ID (e.g. '1abc2de') extracted from the URL")
    title: str
    url: str
    author: str = ""
    score: int = 0
    num_comments: int = 0
    age_text: str = ""  # raw ISO timestamp from Reddit
    age_hours: float | None = None
    engagement: float = 0.0
    post_type: str = ""
    snippet: str = ""


class ThreadComment(BaseModel):
    author: str = ""
    text: str
    score: int = 0


class ThreadContext(BaseModel):
    post_id: str
    subreddit: str
    title: str
    url: str
    author: str = ""
    body: str = ""
    is_locked_or_removed: bool = False
    top_comments: list[ThreadComment] = Field(default_factory=list)


async def pause(scale: float, min_sec: float, max_sec: float) -> None:
    """Sleep a randomized duration scaled by the configured pace (lower scale = faster)."""
    await asyncio.sleep(random.uniform(min_sec, max_sec) * scale)


_INSTALL_ERROR_HOOK_JS = r"""
(() => {
  if (window.__redditErrorHookInstalled) return true;
  window.__redditErrorHookInstalled = true;
  window.__redditErrorLog = window.__redditErrorLog || [];
  const pushErr = (status, url, error) => {
    window.__redditErrorLog.push({
      ts: new Date().toISOString(),
      status: status || 0,
      url: String(url || '').slice(0, 180),
      error: String(error || '').slice(0, 300),
    });
    if (window.__redditErrorLog.length > 50) window.__redditErrorLog = window.__redditErrorLog.slice(-50);
  };
  const origFetch = window.fetch;
  if (origFetch) {
    window.fetch = async function(...args) {
      const url = typeof args[0] === 'string' ? args[0] : (args[0] && args[0].url) || '';
      const resp = await origFetch.apply(this, args);
      try {
        if (resp.status === 429 || resp.status === 403 || resp.status >= 500) {
          const retryAfter = resp.headers ? resp.headers.get('retry-after') : '';
          pushErr(resp.status, url, `HTTP ${resp.status}${retryAfter ? ' Retry-After=' + retryAfter : ''}`);
        }
      } catch (_) {}
      return resp;
    };
  }
  return true;
})()
"""

_BLOCK_CHECK_JS = r"""
(() => {
  const t = (document.body ? document.body.innerText : '').slice(0, 800).toLowerCase();
  if (t.includes('blocked by network security')) return 'blocked by network security';
  if (t.includes('too many requests')) return 'too many requests (429)';
  if (t.includes('whoa there')) return 'rate limited ("whoa there")';
  return '';
})()
"""


async def drain_reddit_errors(tab: CDPTab) -> list[dict[str, Any]]:
    """Return and clear Reddit HTTP errors (429/403/5xx) captured by the in-page fetch hook."""
    try:
        res = await tab.evaluate(
            "(() => { const e = window.__redditErrorLog || []; window.__redditErrorLog = []; return e; })()"
        )
    except Exception:
        return []
    return res if isinstance(res, list) else []


async def goto(tab: CDPTab, url: str, ready_js: str, timeout: float = 12.0) -> None:
    """Navigate and wait until `ready_js` is truthy; raises RedditBlocked on a block/429 page."""
    await tab.navigate(url)
    ready = await tab.wait_for(ready_js, timeout=timeout)
    await tab.evaluate(_INSTALL_ERROR_HOOK_JS)
    if not ready:
        reason = await tab.evaluate(_BLOCK_CHECK_JS)
        if reason:
            raise RedditBlocked(f"{reason} at {url}")
        logger.warning("[%s] page not ready after %.0fs: %s", tab.name, timeout, url)


_FEED_READY_JS = "document.querySelectorAll('shreddit-post, .thing.link').length > 0"
_THREAD_READY_JS = "!!document.querySelector('shreddit-post, .thing.link, .expando')"
_COUNT_POSTS_JS = "document.querySelectorAll('shreddit-post, .thing.link').length"

_EXTRACT_FEED_JS = r"""
(() => {
  const posts = [];
  const seen = new Set();

  for (const el of document.querySelectorAll('shreddit-post')) {
    if (el.hasAttribute('is-promoted') || el.getAttribute('ad-events')) continue;
    const postId = (el.getAttribute('id') || '').replace(/^t3_/, '');
    const title = (el.getAttribute('post-title') || '').trim();
    let permalink = el.getAttribute('permalink') || '';
    if (!permalink) {
      const a = el.querySelector('a[slot="full-post-link"], a[slot="title"]');
      if (a) permalink = a.getAttribute('href') || '';
    }
    if (!postId || !title || !permalink || seen.has(postId)) continue;
    seen.add(postId);
    const url = permalink.startsWith('http') ? permalink : ('https://www.reddit.com' + permalink);
    const bodyEl = el.querySelector('[slot="text-body"]');
    posts.push({
      post_id: postId,
      title,
      url,
      author: el.getAttribute('author') || '',
      score: parseInt(el.getAttribute('score') || '0', 10) || 0,
      num_comments: parseInt(el.getAttribute('comment-count') || '0', 10) || 0,
      age_text: el.getAttribute('created-timestamp') || '',
      post_type: el.getAttribute('post-type') || '',
      snippet: bodyEl ? bodyEl.innerText.trim().slice(0, 500) : '',
    });
  }

  if (posts.length === 0) {  // old.reddit.com fallback
    for (const el of document.querySelectorAll('.thing.link:not(.promoted)')) {
      const postId = (el.getAttribute('data-fullname') || '').replace(/^t3_/, '');
      const titleEl = el.querySelector('a.title');
      const title = titleEl ? titleEl.innerText.trim() : '';
      const permalink = el.getAttribute('data-permalink') || '';
      if (!postId || !title || !permalink || seen.has(postId)) continue;
      seen.add(postId);
      posts.push({
        post_id: postId,
        title,
        url: permalink.startsWith('http') ? permalink : ('https://www.reddit.com' + permalink),
        author: el.getAttribute('data-author') || '',
        score: parseInt(el.getAttribute('data-score') || '0', 10) || 0,
        num_comments: parseInt(el.getAttribute('data-comments-count') || '0', 10) || 0,
        age_text: '', post_type: '', snippet: '',
      });
    }
  }
  return posts;
})()
"""

_EXTRACT_THREAD_JS = r"""
(() => {
  let author = '', body = '', isLockedOrRemoved = false;
  const topComments = [];

  const postEl = document.querySelector('shreddit-post');
  if (postEl) {
    author = postEl.getAttribute('author') || '';
    if (
      postEl.hasAttribute('is-locked') || postEl.hasAttribute('locked') ||
      postEl.hasAttribute('is-removed') || postEl.getAttribute('removed-by-category') ||
      postEl.hasAttribute('archived') || postEl.hasAttribute('is-archived')
    ) isLockedOrRemoved = true;
    const bodyEl = postEl.querySelector('[slot="text-body"]');
    body = bodyEl ? bodyEl.innerText.trim() : '';
  }

  const pageText = (document.body ? document.body.innerText : '').toLowerCase();
  if (
    pageText.includes('this post was removed by') ||
    pageText.includes("removed by reddit's filters") ||
    pageText.includes('comments are locked') ||
    pageText.includes('this thread is archived') ||
    body.trim() === '[removed]'
  ) isLockedOrRemoved = true;

  for (const c of document.querySelectorAll('shreddit-comment')) {
    if (topComments.length >= 8) break;
    const textEl = c.querySelector('[slot="comment"]');
    const text = textEl ? textEl.innerText.trim() : '';
    if (text) {
      topComments.push({
        author: c.getAttribute('author') || 'anon',
        score: parseInt(c.getAttribute('score') || '0', 10) || 0,
        text: text.slice(0, 600),
      });
    }
  }

  if (!body && !topComments.length) {  // old.reddit.com fallback
    const exp = document.querySelector('.expando .usertext-body');
    if (exp) body = exp.innerText.trim();
    for (const c of document.querySelectorAll('.commentarea .comment .usertext-body')) {
      if (topComments.length >= 8) break;
      const text = c.innerText.trim();
      if (text) topComments.push({ author: 'anon', text: text.slice(0, 600), score: 0 });
    }
  }
  return { author, body: body.slice(0, 2000), is_locked_or_removed: isLockedOrRemoved, top_comments: topComments };
})()
"""


def _enrich(post: FeedPost) -> FeedPost:
    post.age_hours = parse_age_hours(post.age_text)
    post.engagement = engagement_score(post.score, post.num_comments, post.age_hours)
    return post


async def extract_feed_posts(tab: CDPTab, max_posts: int = 20) -> list[FeedPost]:
    """Extract currently loaded posts from the feed DOM, with engagement metrics computed."""
    raw_posts = await tab.evaluate(_EXTRACT_FEED_JS) or []
    return [_enrich(FeedPost.model_validate(item)) for item in raw_posts[:max_posts]]


def feed_url(subreddit: str, sort: str) -> str:
    url = f"https://www.reddit.com/r/{subreddit}/{sort}/"
    return url + "?t=day" if sort == "top" else url


async def browse_feed(
    tab: CDPTab,
    *,
    subreddit: str,
    sort: str = "hot",
    max_posts: int = 20,
    pace: float = 0.4,
    max_scrolls: int = 6,
) -> list[FeedPost]:
    """Open a subreddit feed, scroll until `max_posts` have loaded, and extract them."""
    url = feed_url(subreddit, sort)
    logger.info("[%s] Scanning feed %s", tab.name, url)
    await goto(tab, url, _FEED_READY_JS)

    loaded = await tab.evaluate(_COUNT_POSTS_JS) or 0
    for _ in range(max_scrolls):
        if loaded >= max_posts:
            break
        await tab.evaluate("window.scrollBy({top: Math.round(window.innerHeight * 0.9), behavior: 'instant'})")
        await pause(pace, 1.0, 2.0)
        now_loaded = await tab.evaluate(_COUNT_POSTS_JS) or 0
        if now_loaded <= loaded:
            await pause(pace, 1.0, 2.0)  # give lazy loading one more chance
            now_loaded = await tab.evaluate(_COUNT_POSTS_JS) or 0
            if now_loaded <= loaded:
                break
        loaded = now_loaded

    posts = await extract_feed_posts(tab, max_posts=max_posts)
    logger.info("[%s] Extracted %d posts from r/%s/%s", tab.name, len(posts), subreddit, sort)
    return posts


async def read_thread(
    tab: CDPTab,
    *,
    post: FeedPost,
    subreddit: str,
    pace: float = 0.4,
) -> ThreadContext:
    """Open a thread, let comments render, and extract the body and top comments."""
    logger.info("[%s] Reading thread %s", tab.name, post.url)
    await goto(tab, post.url, _THREAD_READY_JS)
    await pause(pace, 1.0, 2.0)
    await tab.evaluate("window.scrollBy({top: 700, behavior: 'instant'})")
    await tab.wait_for("document.querySelectorAll('shreddit-comment').length > 0", timeout=4.0)

    data = await tab.evaluate(_EXTRACT_THREAD_JS) or {}
    comments = [ThreadComment.model_validate(c) for c in (data.get("top_comments") or [])]
    ctx = ThreadContext(
        post_id=post.post_id,
        subreddit=subreddit,
        title=post.title,
        url=post.url,
        author=str(data.get("author") or post.author or ""),
        body=str(data.get("body") or post.snippet or ""),
        is_locked_or_removed=bool(data.get("is_locked_or_removed", False)),
        top_comments=comments,
    )
    logger.info(
        "[%s] Read thread %s (body=%d chars, comments=%d, locked_or_removed=%s)",
        tab.name,
        post.post_id,
        len(ctx.body),
        len(ctx.top_comments),
        ctx.is_locked_or_removed,
    )
    return ctx
