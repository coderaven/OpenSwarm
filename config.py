"""Shared model configuration helpers — read by all agents at startup."""

import os

OPENCLAW_MODEL_PREFIX = "openclaw/"
OPENCLAW_DEFAULT_ALIAS = "openclaw"
OPENCLAW_PROXY_ALIAS = "openclaw:main"


def get_default_model(fallback: str = "gpt-5.2"):
    """Return the configured default model for standard agents."""
    model = os.getenv("DEFAULT_MODEL", fallback).strip() or fallback
    return _resolve(model)


def is_openai_provider() -> bool:
    """Return True when the configured provider supports native OpenAI Responses extras.

    OpenAI model IDs never contain a slash (e.g. 'gpt-5.2', 'o3').
    Any 'provider/model' string is treated as a LiteLLM-routed model.

    OpenClaw routes are excluded: OpenClaw owns thinking/reasoning internally and
    does not accept the `reasoning` field in the Responses request body.  Passing
    it causes a 400 'Unrecognized keys' error from the upstream provider.
    """
    raw = os.getenv("DEFAULT_MODEL", "")
    if _is_openclaw_model(raw):
        return False
    return "/" not in raw


def is_openclaw_provider() -> bool:
    """Return True when DEFAULT_MODEL should be routed through OpenClaw."""
    return _is_openclaw_model(os.getenv("DEFAULT_MODEL", ""))


def _resolve(model: str):
    """Resolve configured model aliases into Agency Swarm model objects.

    Supported forms:
    - 'gpt-5.2': direct OpenAI model ID
    - 'litellm/<model>' or '<provider>/<model>': LiteLLM-routed model
    - 'openclaw' or 'openclaw:main': OpenClaw proxy default model
    - 'openclaw/<provider>/<model>': OpenClaw proxy using that provider model
    """
    if _is_openclaw_model(model):
        return _resolve_openclaw(model)
    if "/" not in model:
        return model
    bare = model[len("litellm/") :] if model.startswith("litellm/") else model
    try:
        from agency_swarm import LitellmModel  # noqa: PLC0415

        return LitellmModel(model=bare)
    except ImportError:
        return model


def _is_openclaw_model(model: str) -> bool:
    normalized = (model or "").strip()
    return (
        normalized == OPENCLAW_DEFAULT_ALIAS
        or normalized.startswith("openclaw:")
        or normalized.startswith(OPENCLAW_MODEL_PREFIX)
    )


def _resolve_openclaw(model: str):
    normalized = (model or "").strip()
    provider_model = None
    proxy_model = OPENCLAW_DEFAULT_ALIAS

    if normalized.startswith(OPENCLAW_MODEL_PREFIX):
        provider_model = normalized[len(OPENCLAW_MODEL_PREFIX) :].strip()
    elif normalized == OPENCLAW_DEFAULT_ALIAS:
        provider_model = os.getenv("OPENCLAW_PROVIDER_MODEL", "").strip() or None
    else:
        proxy_model = normalized

    if provider_model:
        os.environ.setdefault("OPENCLAW_PROVIDER_MODEL", provider_model)

    try:
        return _build_openclaw_gateway_model(
            proxy_model=proxy_model,
            provider_model=provider_model,
        )
    except ImportError:
        return model


def _build_openclaw_gateway_model(proxy_model: str, provider_model: str | None):
    """Build a Responses model that talks to OpenClaw's gateway directly.

    OpenClaw's `/v1/responses` endpoint keeps `model` as an agent selector
    (`openclaw` or `openclaw/<agent>`). Provider routing is selected with the
    `x-openclaw-model` header, so OpenClaw can still own provider auth and token
    refresh for OAuth-backed providers such as `openai-codex`.

    The OpenClaw schema validates the request body strictly and does not accept
    the `include` or `text` fields that the openai-agents SDK sends by default.
    We patch the AsyncOpenAI client's http transport to strip those keys before
    the request is sent.
    """
    from agents.models.openai_responses import OpenAIResponsesModel  # noqa: PLC0415
    from openai import AsyncOpenAI  # noqa: PLC0415
    import httpx  # noqa: PLC0415

    port = os.getenv("OPENCLAW_PORT", "18789").strip() or "18789"
    host = os.getenv("OPENCLAW_HOST", "127.0.0.1").strip() or "127.0.0.1"
    token = os.getenv("OPENCLAW_GATEWAY_TOKEN", "openclaw-local-token").strip()
    base_url = os.getenv("OPENCLAW_RESPONSES_BASE_URL", f"http://{host}:{port}/v1")

    default_headers = {}
    if provider_model:
        default_headers["x-openclaw-model"] = provider_model

    # Strip SDK-added fields that OpenClaw's strict schema rejects.
    _OPENCLAW_STRIP_KEYS = frozenset({"include", "text", "reasoning"})

    class _OpenClawTransport(httpx.AsyncHTTPTransport):
        """Intercept Responses requests and strip OpenClaw-incompatible keys."""

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            import json as _json  # noqa: PLC0415

            if request.method == "POST" and b"/v1/responses" in request.url.raw_path:
                try:
                    body = _json.loads(request.content)
                    modified = {k: v for k, v in body.items() if k not in _OPENCLAW_STRIP_KEYS}
                    if modified != body:
                        new_content = _json.dumps(modified).encode()
                        headers = dict(request.headers)
                        headers["content-length"] = str(len(new_content))
                        request = httpx.Request(
                            method=request.method,
                            url=request.url,
                            headers=headers,
                            content=new_content,
                        )
                except Exception:
                    pass  # leave request unmodified on parse failure
            return await super().handle_async_request(request)

    client = AsyncOpenAI(
        base_url=base_url,
        api_key=token,
        default_headers=default_headers,
        http_client=httpx.AsyncClient(
            transport=_OpenClawTransport(),
            timeout=120.0,
        ),
    )
    responses_model = OpenAIResponsesModel(model=proxy_model, openai_client=client)
    if provider_model:
        responses_model._agency_swarm_usage_model_name = provider_model
        responses_model._agency_swarm_default_model_name = provider_model.rpartition("/")[2]
    return responses_model
