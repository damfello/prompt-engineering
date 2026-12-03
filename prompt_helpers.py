"""Shared provider helpers for the prompt-engineering notebooks."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import APIError
from httpx import HTTPError
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import LangChainException
from langchain_core.language_models import BaseChatModel
from openai import OpenAIError
from openrouter.errors import OpenRouterError
from pydantic import SecretStr

load_dotenv(dotenv_path=Path(".env"), override=False)


class BadRequestError(ValueError):
    """The selected provider rejected the request with HTTP 400."""


@dataclass(frozen=True)
class ProviderConfig:
    """Model adapter and environment settings for one chat provider."""

    name: str
    model_provider: str
    api_key_env: str
    model_env: str
    default_model: str


PROVIDERS = {
    "google": ProviderConfig(
        name="google",
        model_provider="google_genai",
        api_key_env="GOOGLE_API_KEY",
        model_env="GOOGLE_MODEL",
        default_model="gemma-4-26b-a4b-it",
    ),
    "groq": ProviderConfig(
        name="groq",
        model_provider="groq",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-20b",
    ),
    "mistral": ProviderConfig(
        name="mistral",
        model_provider="mistralai",
        api_key_env="MISTRAL_API_KEY",
        model_env="MISTRAL_MODEL",
        default_model="ministral-14b-latest",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        model_provider="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        model_env="OPENROUTER_MODEL",
        default_model="google/gemma-4-26b-a4b-it:free",
    ),
    "openai": ProviderConfig(
        name="openai",
        model_provider="openai",
        api_key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
        default_model="gpt-6-luna",
    ),
}


def selected_provider() -> ProviderConfig:
    """Read the provider switch once, and fail clearly for unsupported values."""

    provider_name = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider_name not in PROVIDERS:
        supported = ", ".join(PROVIDERS)
        raise ValueError(f"LLM_PROVIDER must be one of: {supported}")
    return PROVIDERS[provider_name]


def client_and_model() -> tuple[BaseChatModel | None, str, ProviderConfig, str | None]:
    """Return a configured client, or a reason why dry-run mode is active."""

    provider = selected_provider()
    api_key = os.getenv(provider.api_key_env)
    model = os.getenv(provider.model_env, provider.default_model)
    if not api_key:
        reason = (
            f"Dry run: set {provider.api_key_env} in .env to call {provider.name}. "
            "The surrounding code still runs so you can inspect the workflow."
        )
        return None, model, provider, reason
    # OpenRouter uses milliseconds and otherwise retains SDK-level retries.
    fallback = os.getenv("OPENROUTER_FALLBACK_MODEL", "openrouter/free").strip()
    options: dict[str, Any] = (
        {
            "model_kwargs": {
                "retries": None,
                "models": [model, fallback] if fallback else None,
            },
            "openrouter_provider": {"require_parameters": True},
        }
        if provider.name == "openrouter"
        else {"vertexai": False}
        if provider.name == "google"
        else {"reasoning_effort": "none"}
        if provider.name == "openai"
        else {}
    )
    return (
        init_chat_model(
            model=model,
            model_provider=provider.model_provider,
            api_key=SecretStr(api_key),
            timeout=30000 if provider.name == "openrouter" else 30,
            max_retries=0,
            max_tokens=1024,
            **options,
        ),
        model,
        provider,
        None,
    )


def dry_target_text(prompt: str) -> str:
    """Extract the final user example from a rendered classification prompt."""

    matches = re.findall(
        r'(?:Customer message|Message):\s*"?(.+?)(?:"?\s*(?:Category|Label):|\Z)',
        prompt,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return matches[-1].strip() if matches else prompt


def dry_category_for_prompt(prompt: str) -> str:
    """Return a deterministic support category for dry-run classification demos."""

    lowered = dry_target_text(prompt).lower()
    if any(word in lowered for word in ["invoice", "charged", "payment", "refund"]):
        return "BILLING"
    if any(
        word in lowered
        for word in ["login", "password", "mfa", "authenticator", "locked account"]
    ):
        return "ACCOUNT_ACCESS"
    if any(
        word in lowered
        for word in ["error", "bug", "500", "broken", "export", "timeout", "times out"]
    ):
        return "BUG_REPORT"
    if any(word in lowered for word in ["dark mode", "feature", "add "]):
        return "FEATURE_REQUEST"
    return "OTHER"


def dry_structured_payload(prompt: str) -> dict[str, object]:
    """Build deterministic JSON for structured-output examples."""

    label = dry_category_for_prompt(prompt)
    if label == "BUG_REPORT" or (
        label == "BILLING"
        and any(word in prompt.lower() for word in ["failure", "dispute", "charged"])
    ):
        priority = "high"
    else:
        priority = "medium"
    return {
        "label": label,
        "priority": priority,
        "summary": "Dry-run structured response for a support request.",
        "confidence": 0.72,
    }


def dry_chat(
    messages: list[dict[str, str]], response_format: dict[str, Any] | None = None
) -> str:
    """Small deterministic stand-in used when no API key is configured."""

    latest_user = next(
        (
            message["content"]
            for message in reversed(messages)
            if message["role"] == "user"
        ),
        "",
    )
    if response_format and response_format.get("type") == "json_object":
        return json.dumps(dry_structured_payload(latest_user), indent=2)
    lowered_user = latest_user.lower()
    if (
        "category:" in lowered_user
        or "label:" in lowered_user
        or "classify" in lowered_user
    ):
        return dry_category_for_prompt(latest_user)
    if "return json" in lowered_user:
        # Without JSON mode, live models usually wrap JSON in a markdown code fence.
        payload = json.dumps(dry_structured_payload(latest_user), indent=2)
        return f"```json\n{payload}\n```"
    return (
        "DRY RUN RESPONSE\n"
        "- Configure .env with a provider key to replace this with a live model response.\n"
        f"- Last user message preview: {latest_user[:160]}"
    )


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    response_format: dict[str, Any] | None = None,
) -> str:
    """Call the selected provider, falling back to dry-run text when no key exists."""

    client, _, provider, dry_reason = client_and_model()
    if client is None:
        print(dry_reason)
        return dry_chat(messages, response_format=response_format)

    request: dict[str, Any] = {
        "temperature": temperature,
    }
    if response_format is not None:
        request["response_format"] = response_format

    try:
        response = client.invoke(messages, **request)
    except IndexError as error:
        raise ValueError("The provider returned no choices.") from error
    except (
        APIError,
        OpenAIError,
        HTTPError,
        OpenRouterError,
        LangChainException,
    ) as error:
        error.add_note(
            f"{provider.name}: check the API key, quota or service availability "
            "before retrying. No simulated answer was substituted."
        )
        status = getattr(error, "status_code", None) or getattr(
            getattr(error, "response", None), "status_code", None
        )
        if status == 400:
            raise BadRequestError(
                "The provider rejected the request (HTTP 400)."
            ) from error
        raise
    reason = response.response_metadata.get("finish_reason")
    if str(reason).lower() != "stop":
        raise ValueError(f"Incomplete provider response: {reason}.")
    content = response.text
    if not content.strip():
        raise ValueError("The provider returned no answer text.")
    return content
