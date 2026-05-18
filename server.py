# FastAPI entry point — run with: python server.py

import logging
import os

from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)

from agency_swarm.integrations.fastapi import run_fastapi
from config import is_openclaw_provider
from swarm import create_agency

PORT = int(os.getenv("PORT", "8080"))


def create_app():
    """Create the FastAPI app, optionally launching the OpenClaw sidecar.

    When DEFAULT_MODEL is set to an OpenClaw alias the agents call the sidecar
    gateway's /v1/responses endpoint directly (via the model object built by
    config._build_openclaw_gateway_model).  The FastAPI app itself does NOT need
    to mount /openclaw/* proxy routes — that approach caused a redirect loop
    where agency_swarm re-resolved the base URL to port 8080 (FastAPI) instead
    of the sidecar port.  We run the sidecar via the OpenClawRuntime helper so
    we get the full lifecycle (start/stop), but we skip attach_openclaw_to_fastapi.
    """
    app = run_fastapi(
        agencies={
            # you must export your create agency function here
            "open-swarm": create_agency,
        },
        port=PORT,
        server_url=os.getenv("SERVER_URL"),
        return_app=True,
        enable_logging=True,
        allowed_local_file_dirs=[
            "./uploads",
        ],
    )

    if is_openclaw_provider():
        _mount_openclaw_sidecar_lifecycle(app)

    return app


def _mount_openclaw_sidecar_lifecycle(app) -> None:
    """Start/stop the OpenClaw sidecar alongside the FastAPI app lifecycle.

    We do NOT call attach_openclaw_to_fastapi because that mounts /openclaw/v1
    routes and registers current-app proxy defaults, which redirects model
    resolution to port 8080 (this FastAPI server) instead of the sidecar port.
    Instead we just manage the runtime lifecycle.
    """
    import asyncio
    from contextlib import asynccontextmanager
    from typing import AsyncIterator, Any

    from agency_swarm.integrations.openclaw import (
        OpenClawIntegrationConfig,
        OpenClawRuntime,
    )  # noqa: PLC0415

    config = OpenClawIntegrationConfig.from_env()
    runtime = OpenClawRuntime(config)

    existing_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _openclaw_lifecycle(inner_app) -> AsyncIterator[Any]:
        async with existing_lifespan(inner_app) as lifespan_state:
            if config.autostart:
                await asyncio.to_thread(runtime.start)
            else:
                import logging as _logging
                _logging.getLogger(__name__).info(
                    "OpenClaw runtime listening at %s", config.upstream_base_url
                )
            try:
                yield lifespan_state
            finally:
                if config.autostart:
                    await asyncio.to_thread(runtime.stop)

    app.router.lifespan_context = _openclaw_lifecycle


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host=os.getenv("HOST", "0.0.0.0"), port=PORT)
