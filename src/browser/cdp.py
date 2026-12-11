"""Minimal async Chrome DevTools Protocol client: one websocket per tab, so tabs run in parallel."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
from typing import Any

import websockets

logger = logging.getLogger(__name__)

# Heavy assets are useless for text extraction; blocking them makes pages load much faster.
BLOCKED_URL_PATTERNS = [
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.avif", "*.svg", "*.ico",
    "*.mp4", "*.webm", "*.m3u8", "*.woff", "*.woff2", "*.ttf",
    "*://v.redd.it/*", "*://preview.redd.it/*", "*://i.redd.it/*", "*://external-preview.redd.it/*",
]


class CDPError(RuntimeError):
    """Raised when Chrome rejects a CDP command or the connection is lost."""


class CDPConnection:
    """One CDP websocket (browser-level or page-level) with request/response correlation."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self._ws: Any = None
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader: asyncio.Task[None] | None = None
        self.closed = True

    async def connect(self) -> None:
        self._ws = await websockets.connect(self.ws_url, max_size=None, ping_interval=None)
        self.closed = False
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                fut = self._pending.pop(msg.get("id", -1), None)
                if fut is not None and not fut.done():
                    fut.set_result(msg)
        except Exception as exc:
            logger.debug("CDP reader stopped: %s", exc)
        finally:
            self.closed = True
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(CDPError("CDP connection closed"))
            self._pending.clear()

    async def send(self, method: str, timeout: float = 30.0, **params: Any) -> dict[str, Any]:
        if self.closed or self._ws is None:
            raise CDPError("CDP connection is closed")
        msg_id = next(self._ids)
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = fut
        await self._ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
        try:
            msg = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending.pop(msg_id, None)
            raise CDPError(f"CDP {method} timed out after {timeout:g}s") from exc
        if "error" in msg:
            raise CDPError(f"CDP {method} failed: {msg['error']}")
        return msg.get("result", {})

    async def close(self) -> None:
        self.closed = True
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._reader is not None:
            self._reader.cancel()


class CDPTab:
    """A single Chrome tab/window controlled over its own websocket."""

    def __init__(self, conn: CDPConnection, target_id: str, name: str = "") -> None:
        self.conn = conn
        self.target_id = target_id
        self.name = name or target_id[:6]

    @property
    def alive(self) -> bool:
        return not self.conn.closed

    async def send(self, method: str, timeout: float = 30.0, **params: Any) -> dict[str, Any]:
        return await self.conn.send(method, timeout=timeout, **params)

    async def setup(self, block_media: bool) -> None:
        await self.send("Page.enable")
        await self.send("Runtime.enable")
        if block_media:
            await self.send("Network.enable")
            await self.send("Network.setBlockedURLs", urls=BLOCKED_URL_PATTERNS)

    async def evaluate(self, expression: str, timeout: float = 30.0) -> Any:
        """Evaluate JS in the page; returns the JSON-able value, or None on a JS exception."""
        res = await self.send(
            "Runtime.evaluate",
            timeout=timeout,
            expression=expression,
            returnByValue=True,
            awaitPromise=True,
        )
        if "exceptionDetails" in res:
            logger.debug("[%s] JS exception: %s", self.name, str(res["exceptionDetails"])[:300])
            return None
        return res.get("result", {}).get("value")

    async def navigate(self, url: str) -> None:
        res = await self.send("Page.navigate", url=url)
        if res.get("errorText"):
            raise CDPError(f"Navigation to {url} failed: {res['errorText']}")

    async def wait_for(self, condition_js: str, timeout: float = 10.0, interval: float = 0.25) -> bool:
        """Poll a JS boolean expression until true or timeout."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            try:
                if await self.evaluate(condition_js, timeout=5.0):
                    return True
            except CDPError:
                pass
            await asyncio.sleep(interval)
        return False

    async def close(self, browser_conn: CDPConnection | None = None) -> None:
        await self.conn.close()
        if browser_conn is not None and not browser_conn.closed:
            try:
                await browser_conn.send("Target.closeTarget", timeout=5.0, targetId=self.target_id)
            except Exception as exc:
                logger.debug("closeTarget failed: %s", exc)
