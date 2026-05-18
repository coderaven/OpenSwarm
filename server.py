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
    """Create the FastAPI app, optionally attaching the OpenClaw proxy.

    When DEFAULT_MODEL is set to an OpenClaw alias, Agency Swarm agents call the
    mounted /openclaw/v1 Responses proxy. OpenClaw remains responsible for its
    own provider auth, including OpenAI Codex OAuth/subscription refresh.
    """
    if is_openclaw_provider():
        _configure_openclaw_proxy_defaults(PORT)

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
        from agency_swarm.integrations.openclaw import (
            attach_openclaw_to_fastapi,
        )  # noqa: PLC0415

        attach_openclaw_to_fastapi(app)

    return app


def _configure_openclaw_proxy_defaults(port: int) -> None:
    """Point the default in-process OpenClaw model at this FastAPI app."""
    if not os.getenv("OPENCLAW_PROXY_BASE_URL") and not os.getenv(
        "OPENCLAW_PROXY_PORT"
    ):
        os.environ["OPENCLAW_PROXY_PORT"] = str(port)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host=os.getenv("HOST", "0.0.0.0"), port=PORT)
