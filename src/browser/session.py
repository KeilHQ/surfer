"""Launches/attaches a persistent local Chrome and hands out independent tabs over raw CDP."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import httpx

from src.browser.cdp import CDPConnection, CDPTab
from src.config import Settings

logger = logging.getLogger(__name__)

WINDOWS_CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe",
]

CHROME_ARGS = [
    "--no-first-run",
    "--no-default-browser-check",
    # Keep background tabs/windows running at full speed so parallel sessions don't stall.
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
]


def detect_chrome_executable(configured_path: str = "") -> str | None:
    """Resolve a local Chrome executable path if configured or present on the system."""
    if configured_path:
        return configured_path
    for candidate in WINDOWS_CHROME_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("chromium")


def cleanup_orphan_chrome_for_profile(user_data_dir: Path) -> None:
    """Terminate any leftover Chrome process locked onto our dedicated `user_data_dir`."""
    resolved = str(user_data_dir.resolve())
    if os.name == "nt":
        ps_cmd = (
            f"Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | "
            f"Where-Object {{ $_.CommandLine -like '*{resolved}*' }} | "
            f"ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                timeout=8,
                check=False,
            )
        except Exception as exc:
            logger.debug("Orphan Chrome cleanup skipped: %s", exc)

    for lock_name in ("SingletonLock", "SingletonCookie", "SingletonSocket", "DevToolsActivePort"):
        lock_file = user_data_dir / lock_name
        if lock_file.exists():
            try:
                lock_file.unlink()
            except OSError:
                pass


class ChromeController:
    """Owns one Chrome instance (launched by us, or attached via CHROME_CDP_URL) and its tabs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int = 0
        self._browser_conn: CDPConnection | None = None
        self._tabs: list[CDPTab] = []
        self._launched_by_us = False

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.settings.chrome_cdp_url:
            await self._attach(self.settings.chrome_cdp_url)
        else:
            await self._launch()

    async def _attach(self, cdp_url: str) -> None:
        parsed = urlparse(cdp_url)
        self._port = parsed.port or 9222
        logger.info("Attaching to existing Chrome at %s", cdp_url)
        await self._connect_browser()

    async def _launch(self) -> None:
        self.settings.ensure_directories()
        profile = self.settings.chrome_user_data_dir.resolve()
        cleanup_orphan_chrome_for_profile(profile)
        executable = detect_chrome_executable(self.settings.chrome_executable_path)
        if not executable:
            raise RuntimeError("Chrome executable not found. Set CHROME_EXECUTABLE_PATH in .env.")
        args = [executable, f"--user-data-dir={profile}", "--remote-debugging-port=0", *CHROME_ARGS, "about:blank"]
        logger.info("Launching Chrome (profile=%s, exe=%s)", profile, executable)
        self._proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._launched_by_us = True

        port_file = profile / "DevToolsActivePort"
        for _ in range(100):  # up to ~20s
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"Chrome exited at start (code {self._proc.returncode}); is another Chrome using {profile}?"
                )
            if port_file.exists():
                lines = port_file.read_text(encoding="utf-8").split()
                if lines and lines[0].isdigit():
                    self._port = int(lines[0])
                    break
            await asyncio.sleep(0.2)
        else:
            raise RuntimeError("Timed out waiting for Chrome's DevTools port.")
        await self._connect_browser()
        logger.info("Chrome ready on debugging port %d", self._port)

    async def _connect_browser(self) -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"http://127.0.0.1:{self._port}/json/version")
            resp.raise_for_status()
            ws_url = resp.json()["webSocketDebuggerUrl"]
        self._browser_conn = CDPConnection(ws_url)
        await self._browser_conn.connect()

    async def is_alive(self) -> bool:
        if self._browser_conn is None or self._browser_conn.closed:
            return False
        if self._proc is not None and self._proc.poll() is not None:
            return False
        try:
            await self._browser_conn.send("Browser.getVersion", timeout=5.0)
            return True
        except Exception:
            return False

    async def stop(self) -> None:
        for tab in list(self._tabs):
            await tab.close()
        self._tabs.clear()
        if self._browser_conn is not None:
            if self._launched_by_us and not self._browser_conn.closed:
                try:
                    await self._browser_conn.send("Browser.close", timeout=3.0)
                except Exception:
                    pass
            await self._browser_conn.close()
            self._browser_conn = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None

    # ------------------------------------------------------------------ tabs
    async def new_tab(self, name: str, url: str = "about:blank", new_window: bool = True) -> CDPTab:
        """Open an independent window/tab with its own websocket (safe to drive in parallel)."""
        if self._browser_conn is None or self._browser_conn.closed:
            raise RuntimeError("Chrome is not connected.")
        res = await self._browser_conn.send(
            "Target.createTarget", url=url, newWindow=new_window
        )
        target_id = res["targetId"]
        conn = CDPConnection(f"ws://127.0.0.1:{self._port}/devtools/page/{target_id}")
        await conn.connect()
        tab = CDPTab(conn, target_id, name=name)
        await tab.setup(block_media=self.settings.block_media)
        self._tabs.append(tab)
        return tab

    async def close_tab(self, tab: CDPTab) -> None:
        await tab.close(self._browser_conn)
        if tab in self._tabs:
            self._tabs.remove(tab)
