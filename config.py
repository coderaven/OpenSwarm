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
    """Return True when the configured provider supports OpenAI Responses settings.

    OpenAI model IDs never contain a slash (e.g. 'gpt-5.2', 'o3').
    Any 'provider/model' string (e.g. 'anthropic/claude-sonnet-4-6',
    'litellm/gemini/gemini-3-flash') is treated as a LiteLLM-routed model.

    The OpenClaw proxy exposes an OpenAI Responses-compatible endpoint, so it
    can also use OpenAI-specific ModelSettings such as reasoning controls.
    """
    return _is_openclaw_model(os.getenv("DEFAULT_MODEL", "")) or "/" not in os.getenv(
        "DEFAULT_MODEL", ""
    )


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
    proxy_model = None

    if normalized.startswith(OPENCLAW_MODEL_PREFIX):
        provider_model = normalized[len(OPENCLAW_MODEL_PREFIX) :].strip()
        proxy_model = (
            os.getenv("OPENCLAW_DEFAULT_MODEL", OPENCLAW_PROXY_ALIAS).strip()
            or OPENCLAW_PROXY_ALIAS
        )
    elif normalized == OPENCLAW_DEFAULT_ALIAS:
        proxy_model = (
            os.getenv("OPENCLAW_DEFAULT_MODEL", OPENCLAW_PROXY_ALIAS).strip()
            or OPENCLAW_PROXY_ALIAS
        )
    else:
        proxy_model = normalized

    if provider_model:
        os.environ.setdefault("OPENCLAW_PROVIDER_MODEL", provider_model)

    try:
        from agency_swarm.integrations.openclaw import (
            build_openclaw_responses_model,
        )  # noqa: PLC0415

        return build_openclaw_responses_model(model=proxy_model)
    except ImportError:
        return model
