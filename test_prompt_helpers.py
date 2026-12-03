"""Exercise native adapters without credentials or real requests."""

import json
import os
import unittest
from unittest.mock import patch

import httpx
import httpx2
from groq import APIError
from openai import OpenAIError
from openrouter.errors import OpenRouterError

import prompt_helpers as helpers


class ProviderBoundaryTests(unittest.TestCase):
    def test_default_models_keep_openrouter_free_and_other_providers_unchanged(self):
        for provider, expected in {
            "google": "gemma-4-26b-a4b-it",
            "groq": "openai/gpt-oss-20b",
            "mistral": "ministral-14b-latest",
            "openrouter": "google/gemma-4-26b-a4b-it:free",
            "openai": "gpt-6-luna",
        }.items():
            with patch.dict(os.environ, {"LLM_PROVIDER": provider}, clear=True):
                self.assertEqual(helpers.client_and_model()[1], expected)

    def call_provider(
        self, provider, *, content="BILLING", reason="stop", status=200, empty=False
    ):
        requests = []
        transport = httpx2 if provider == "openai" else httpx

        def respond(client, request, **kwargs):
            requests.append(request)
            body = {
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "system_fingerprint": None,
                "usage": None,
                "model": "test-model",
                "choices": []
                if empty
                else [
                    {
                        "index": 0,
                        "finish_reason": reason,
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            }
            return transport.Response(status, request=request, json=body)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": provider,
                    f"{provider.upper()}_API_KEY": "test-only",
                    "LANGSMITH_TRACING": "false",
                },
                clear=True,
            ),
            patch.object(transport.Client, "send", respond),
        ):
            try:
                answer = helpers.chat(
                    [{"role": "user", "content": "Return JSON"}],
                    response_format={"type": "json_object"},
                )
            finally:
                self.assertEqual(len(requests), 1)
                body = json.loads(requests[0].content)
                token_key = (
                    "max_completion_tokens" if provider == "openai" else "max_tokens"
                )
                self.assertEqual(body[token_key], 1024)
                if provider == "openai":
                    self.assertEqual(body["model"], "gpt-6-luna")
                    self.assertEqual(body["reasoning_effort"], "none")
                if provider == "openrouter":
                    self.assertEqual(body["models"], [body["model"], "openrouter/free"])
                else:
                    self.assertNotIn("models", body)
                if provider != "openai":
                    self.assertNotIn("max_completion_tokens", body)
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertEqual(requests[0].extensions["timeout"]["read"], 30)
        return answer

    def test_request_limits_and_valid_response(self):
        for provider in ("groq", "mistral", "openrouter", "openai"):
            with self.subTest(provider=provider):
                self.assertEqual(self.call_provider(provider), "BILLING")
                with patch.dict(
                    os.environ,
                    {
                        "LLM_PROVIDER": provider,
                        f"{provider.upper()}_API_KEY": "test-only",
                    },
                    clear=True,
                ):
                    model = helpers.client_and_model()[0]
                    assert model is not None
                    self.assertEqual(model.model_dump()["max_retries"], 0)

    def test_empty_or_truncated_replies_are_rejected(self):
        for provider in ("groq", "mistral", "openrouter", "openai"):
            for reason, content in [
                ("length", "Partial"),
                ("content_filter", "Blocked"),
                (None, "Partial"),
                ("stop", None),
                ("stop", ""),
                ("stop", "  "),
            ]:
                with (
                    self.subTest(provider=provider, reason=reason, content=content),
                    self.assertRaises((ValueError, OpenAIError, OpenRouterError)),
                ):
                    self.call_provider(provider, reason=reason, content=content)
            with (
                self.subTest(provider=provider, empty=True),
                self.assertRaises((ValueError, OpenAIError, OpenRouterError)),
            ):
                self.call_provider(provider, empty=True)

    def test_http_400_remains_catchable_but_quota_errors_are_not_simulated(self):
        for provider in ("groq", "mistral", "openrouter", "openai"):
            with self.subTest(provider=provider):
                with self.assertRaises(helpers.BadRequestError):
                    self.call_provider(provider, status=400)
                with self.assertRaises(
                    (APIError, OpenAIError, httpx.HTTPStatusError, OpenRouterError)
                ) as result:
                    self.call_provider(provider, status=429)
                self.assertIn("No simulated answer", result.exception.__notes__[0])
