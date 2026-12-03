from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth_routes import auth_router
from app.api.routes import router
from app.api.websocket import ws_router
from app.core.config import AppConfig
from app.services.container import AppContainer
from app.services.llm_service import LLMClientProtocol


def create_app(
    *,
    app_config: Optional[AppConfig] = None,
    llm_client: Optional[LLMClientProtocol] = None,
    email_sender_override: Optional[Callable[[str, str, str, str], None]] = None,
) -> FastAPI:
    container = AppContainer(
        app_config=app_config,
        llm_client=llm_client,
        email_sender_override=email_sender_override,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        container.store.set_event_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(
        title=container.config.app_name,
        version=container.config.app_version,
        description="Autonomous University Intelligence System powered by LangGraph, FastAPI, SQLGlot & SQLite.",
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=container.config.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth_router)
    app.include_router(router)
    app.include_router(ws_router)
    return app


app = create_app()
