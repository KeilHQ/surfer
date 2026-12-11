"""Application entrypoint: initializes storage, scheduler, and FastAPI approval server."""

from __future__ import annotations

import asyncio
import logging

import uvicorn

from src.approval.server import create_approval_app
from src.config import LLMGateway, Settings
from src.logging_setup import install_asyncio_exception_logging, setup_logging
from src.memory.db import Database
from src.memory.vector_store import VectorMemory
from src.scheduler.runner import AgentSessionRunner

logger = logging.getLogger(__name__)


async def async_main() -> None:
    settings = Settings()
    settings.ensure_directories()

    log_path = setup_logging(settings.log_dir, settings.log_level)
    install_asyncio_exception_logging(asyncio.get_running_loop())
    logger.info(
        "Starting research agent (parallel_sessions=%s, scheduler=%s, provider=%s, triage_model=%s, draft_model=%s, "
        "log_file=%s)",
        settings.parallel_sessions,
        settings.scheduler_enabled,
        settings.llm_provider,
        settings.triage_model,
        settings.draft_model,
        log_path,
    )

    db = Database(settings.sqlite_db_path)
    await db.init()

    vector_memory = VectorMemory(
        settings.chroma_dir,
        embedding_model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
        openai_base_url=settings.openai_base_url,
    )
    llm = LLMGateway(settings)
    runner = AgentSessionRunner(
        settings=settings,
        db=db,
        vector_memory=vector_memory,
        llm=llm,
    )
    app = create_approval_app(
        settings=settings,
        db=db,
        vector_memory=vector_memory,
        runner=runner,
    )

    runner.start_scheduler()
    config = uvicorn.Config(
        app,
        host=settings.approval_host,
        port=settings.approval_port,
        log_level=settings.log_level.lower(),
        log_config=None,  # use our root handlers so uvicorn output also lands in the log file
    )
    server = uvicorn.Server(config)

    try:
        await server.serve()
    finally:
        logger.info("Shutting down agent.")
        runner.stop_scheduler()
        await runner.close_browser()
        await db.close()


def main() -> None:
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
