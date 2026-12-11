"""Pydantic settings, YAML config loaders, and model-agnostic LLM factory."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLM_EMPTY_RETRIES = 2
LLM_MAX_TOKENS_CAP = 16000


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings (OpenAI-compatible by default)
    llm_provider: Literal["openai_compatible", "openai", "anthropic", "gemini", "ollama"] = (
        "openai_compatible"
    )
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    triage_model: str = "gpt-4o-mini"
    draft_model: str = "gpt-4o"
    embedding_model: str = ""

    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    # Browser settings
    chrome_executable_path: str = ""
    chrome_user_data_dir: Path = PROJECT_ROOT / "data" / "chrome_profile"
    chrome_profile_directory: str = "Default"
    chrome_cdp_url: str = ""

    # Research behavior
    target_skip_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_threshold: float = Field(default=0.82, ge=0.1, le=0.99)
    parallel_sessions: int = Field(default=3, ge=1, le=8)  # concurrent Chrome windows
    pace_scale: float = Field(default=0.4, ge=0.05, le=1.0)  # 1.0 = slow/human, lower = faster
    max_candidates_per_feed: int = Field(default=6, ge=1, le=30)  # threads read per feed scan
    min_engagement_score: float = Field(default=1.0, ge=0.0)  # see src/agent/engagement.py
    block_media: bool = True  # skip images/video/fonts for faster page loads
    continuous_cycle_delay_sec: int = Field(default=30, ge=0)

    # Scheduler
    min_session_interval_minutes: int = Field(default=45, ge=5)
    max_session_interval_minutes: int = Field(default=140, ge=10)
    scheduler_enabled: bool = True

    # Storage & Dashboard server
    data_dir: Path = PROJECT_ROOT / "data"
    sqlite_db_path: Path = PROJECT_ROOT / "data" / "agent.db"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    approval_host: str = "127.0.0.1"
    approval_port: int = 8420
    log_level: str = "INFO"
    log_dir: Path = PROJECT_ROOT / "logs"

    persona_path: Path = PROJECT_ROOT / "config" / "persona.yaml"
    subreddits_path: Path = PROJECT_ROOT / "config" / "subreddits.yaml"

    def ensure_directories(self) -> None:
        """Create local data, profile, and vector store directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chrome_user_data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


class PersonaConfig(BaseModel):
    """Structured persona definition loaded from `config/persona.yaml`."""

    name: str
    handle_hint: str = ""
    age_bracket: str = ""
    location_vibe: str = ""
    backstory: str = ""
    tone: list[str] = Field(default_factory=list)
    style_rules: list[str] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    forbidden_topics: list[str] = Field(default_factory=list)
    banned_phrases: list[str] = Field(default_factory=list)


class SubredditDefaults(BaseModel):
    cooldown_hours: int = 18
    max_posts_to_scan: int = 12
    min_post_score: int = 5
    max_post_age_hours: int = 16
    allowed_actions: list[str] = Field(default_factory=lambda: ["browse", "read", "comment"])


class SubredditRule(BaseModel):
    name: str
    enabled: bool = True
    sort: Literal["hot", "new", "rising", "top"] = "hot"
    cooldown_hours: int = 18
    max_posts_to_scan: int = 12
    min_post_score: int = 5
    max_post_age_hours: int = 16
    allowed_actions: list[str] = Field(default_factory=lambda: ["browse", "read", "comment"])
    custom_rules: list[str] = Field(default_factory=list)


class SubredditsConfig(BaseModel):
    defaults: SubredditDefaults = Field(default_factory=SubredditDefaults)
    subreddits: list[SubredditRule] = Field(default_factory=list)


def load_persona(path: Path | None = None) -> PersonaConfig:
    target = path or (PROJECT_ROOT / "config" / "persona.yaml")
    with target.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PersonaConfig(**raw)


def load_subreddits(path: Path | None = None) -> SubredditsConfig:
    target = path or (PROJECT_ROOT / "config" / "subreddits.yaml")
    with target.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return SubredditsConfig(**raw)


class LLMGateway:
    """Model-agnostic async LLM wrapper centered on OpenAI-compatible APIs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: AsyncOpenAI | None = None

    def _get_openai_client(self) -> AsyncOpenAI:
        if self._client is None:
            if self.settings.llm_provider == "ollama":
                self._client = AsyncOpenAI(
                    api_key=self.settings.openai_api_key or "ollama",
                    base_url=self.settings.ollama_base_url,
                )
            else:
                self._client = AsyncOpenAI(
                    api_key=self.settings.openai_api_key or "missing-key",
                    base_url=self.settings.openai_base_url,
                )
        return self._client

    def has_api_key(self) -> bool:
        if self.settings.llm_provider == "ollama":
            return True
        if self.settings.llm_provider in ("openai_compatible", "openai"):
            key = self.settings.openai_api_key.strip()
            return bool(key and not key.startswith("sk-your-"))
        if self.settings.llm_provider == "anthropic":
            return bool(self.settings.anthropic_api_key.strip())
        if self.settings.llm_provider == "gemini":
            return bool(self.settings.gemini_api_key.strip())
        return False

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tier: Literal["triage", "draft"] = "triage",
        temperature: float = 0.4,
        max_tokens: int = 500,
        json_mode: bool = False,
    ) -> str:
        """Run a chat completion using the configured triage or drafting model."""
        model = (
            self.settings.triage_model
            if tier == "triage"
            else self.settings.draft_model
        )

        if self.settings.llm_provider in ("openai_compatible", "openai", "ollama"):
            client = self._get_openai_client()
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            # Reasoning models (e.g. sarvam-105b) can burn the entire token budget on hidden
            # reasoning and return empty `content` with finish_reason="length". Retry with a
            # larger budget instead of silently returning an empty string.
            content = ""
            for attempt in range(1, LLM_EMPTY_RETRIES + 2):
                started = time.monotonic()
                try:
                    resp = await client.chat.completions.create(**kwargs)
                except Exception:
                    logger.exception(
                        "LLM call failed (tier=%s model=%s attempt=%d)", tier, model, attempt
                    )
                    raise
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                usage = getattr(resp, "usage", None)
                logger.info(
                    "LLM call tier=%s model=%s attempt=%d finish=%s completion_tokens=%s "
                    "max_tokens=%d chars=%d %.1fs",
                    tier,
                    model,
                    attempt,
                    choice.finish_reason,
                    getattr(usage, "completion_tokens", "?"),
                    kwargs["max_tokens"],
                    len(content),
                    time.monotonic() - started,
                )
                if content:
                    return content
                if attempt > LLM_EMPTY_RETRIES:
                    break
                new_budget = min(kwargs["max_tokens"] * 2, LLM_MAX_TOKENS_CAP)
                logger.warning(
                    "LLM returned empty content (finish=%s); retrying with max_tokens %d -> %d",
                    choice.finish_reason,
                    kwargs["max_tokens"],
                    new_budget,
                )
                kwargs["max_tokens"] = new_budget
            logger.error(
                "LLM returned empty content after %d attempts (tier=%s model=%s)",
                LLM_EMPTY_RETRIES + 1,
                tier,
                model,
            )
            return content

        if self.settings.llm_provider == "anthropic":
            import anthropic

            client_ant = anthropic.AsyncAnthropic(api_key=self.settings.anthropic_api_key)
            resp = await client_ant.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return "".join(
                block.text for block in resp.content if getattr(block, "type", "") == "text"
            ).strip()

        if self.settings.llm_provider == "gemini":
            from google import genai
            from google.genai import types

            client_gem = genai.Client(api_key=self.settings.gemini_api_key)
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            resp = await client_gem.aio.models.generate_content(
                model=model,
                contents=user_prompt,
                config=config,
            )
            return (resp.text or "").strip()

        raise ValueError(f"Unsupported LLM provider: {self.settings.llm_provider}")
