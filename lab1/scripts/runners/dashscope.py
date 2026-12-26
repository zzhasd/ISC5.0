"""Shared chat completions client and per-stage validation retries."""

import argparse
import getpass
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, TypeVar

from .schema3 import CLAIM_DRAFT_RETRY_SCHEMA, CLAIM_DRAFT_SCHEMA, Claims, validate_claims
from .utility import UTILITY_PROMPT, UTILITY_SCHEMA, validate_utility_response


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TJUSAI_BASE_URL = "https://tjusai.xzinfra.com/v1"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
STREAM_STALL_SECONDS = 120
DEEPSEEK_STREAM_MAX_SECONDS = 360
RESULT = TypeVar("RESULT")


@dataclass(frozen=True)
class ModelConfig:
    provider: ClassVar[str] = "DashScope"
    base_url_env: ClassVar[str] = "DASHSCOPE_BASE_URL"
    key_env: ClassVar[str] = "DASHSCOPE_API_KEY"
    model: str = "qwen3.8-flash"
    base_url: str = DEFAULT_BASE_URL
    enable_thinking: bool = True
    thinking_budget: int = 1024
    max_tokens: int = 8192
    temperature: float = 0.0


@dataclass(frozen=True)
class DeepSeekConfig(ModelConfig):
    provider: ClassVar[str] = "TJUSAI"
    base_url_env: ClassVar[str] = "TJUSAI_BASE_URL"
    key_env: ClassVar[str] = "TJUSAI_API_KEY"
    model: str = "DeepSeek-V4.1-Flash-1017"
    base_url: str = TJUSAI_BASE_URL
    request_model: str = "DeepSeek-V4.1-Flash"
    reasoning_effort: str = "max"


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=ModelConfig.model)
    parser.add_argument("--base-url", help="Override the selected provider's API base URL.")
    parser.add_argument("--thinking-budget", type=int, default=ModelConfig.thinking_budget)
    parser.add_argument("--max-tokens", type=int, default=ModelConfig.max_tokens)
    parser.add_argument("--key-stdin", action="store_true", help="Read the API key from standard input.")


def read_model_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[ModelConfig, str]:
    if min(args.thinking_budget, args.max_tokens) <= 0:
        parser.error("Token budgets must be positive.")
    deepseek_names = {DeepSeekConfig.model.casefold(), DeepSeekConfig.request_model.casefold()}
    config_type = DeepSeekConfig if args.model.casefold() in deepseek_names else ModelConfig
    config = config_type(
        model=DeepSeekConfig.model if config_type is DeepSeekConfig else args.model,
        base_url=args.base_url or os.environ.get(config_type.base_url_env) or config_type.base_url,
        thinking_budget=args.thinking_budget,
        max_tokens=args.max_tokens,
    )
    if args.key_stdin:
        key = getpass.getpass(f"{config.provider} API key: ") if sys.stdin.isatty() else sys.stdin.readline()
    else:
        key = os.environ.get(config.key_env, "")
    if not key.strip():
        parser.error(f"Set {config.key_env} or supply the key through --key-stdin.")
    return config, key.strip()


class ApiError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool, kind: str | None = None,
                 status: int | None = None, retry_after: str | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.kind = kind
        self.status = status
        self.retry_after = retry_after


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON contains duplicate keys.")
        result[key] = value
    return result


def _reject_constant(_: str):
    raise ValueError("JSON contains a non-finite number.")


def _read_stream(response, *, max_seconds: int | None = None) -> dict:
    envelope: dict = {}
    fragments = []
    finish_reason = None
    started = last_progress = time.monotonic()
    for line in response:
        now = time.monotonic()
        if now - last_progress >= STREAM_STALL_SECONDS:
            raise TimeoutError("The completion stream stopped generating tokens.")
        if max_seconds is not None and now - started >= max_seconds:
            raise TimeoutError("The completion stream exceeded its time limit.")
        if not line.startswith(b"data:"):
            continue
        data = line.removeprefix(b"data:").strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if not isinstance(chunk, dict):
            raise ValueError("Invalid chat completion chunk.")
        if chunk.get("error"):
            return chunk
        for field in ("id", "model", "usage"):
            if chunk.get(field):
                envelope[field] = chunk[field]
        choices = chunk.get("choices") or []
        for choice in choices:
            if choice.get("index", 0) != 0:
                continue
            message = choice.get("delta") or choice.get("message") or {}
            if isinstance(message.get("content"), str):
                fragments.append(message["content"])
            if (
                message.get("content") or message.get("reasoning_content")
                or message.get("reasoning") or choice.get("finish_reason")
            ):
                last_progress = now
            finish_reason = choice.get("finish_reason") or finish_reason
        if finish_reason is not None and chunk.get("usage") and not choices:
            break
    if finish_reason is not None:
        envelope["choices"] = [{"message": {"content": "".join(fragments)}, "finish_reason": finish_reason}]
    return envelope


class DashScope:
    def __init__(self, api_key: str, config: ModelConfig):
        url = urllib.parse.urlsplit(config.base_url)
        if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
            raise ValueError("The API base URL must be HTTPS without embedded credentials or query parameters.")
        self._api_key = api_key
        self.config = config
        self._url = config.base_url.rstrip("/") + "/chat/completions"
        self._opener = urllib.request.build_opener(_NoRedirect())

    def fork(self) -> "DashScope":
        return DashScope(self._api_key, self.config)

    def complete(self, messages: list[dict], stage: str, schema: dict | None) -> tuple[str, dict]:
        config = self.config
        provider = config.provider
        deepseek = isinstance(config, DeepSeekConfig)
        payload = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if deepseek:
            payload.update(
                model=config.request_model,
                reasoning_effort=config.reasoning_effort,
                thinking_token_budget=config.thinking_budget,
                stream=True,
                stream_options={"include_usage": True},
            )
        else:
            payload.update(enable_thinking=config.enable_thinking, thinking_budget=config.thinking_budget)
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": stage, "strict": True, "schema": schema},
            }
        request = urllib.request.Request(
            self._url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=90) as response:
                if response.headers.get_content_type() == "text/event-stream":
                    body = _read_stream(response, max_seconds=DEEPSEEK_STREAM_MAX_SECONDS if deepseek else None)
                else:
                    body = json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                try:
                    detail = json.load(error)
                    message = str(detail.get("error", detail)).replace(self._api_key, "[REDACTED]")
                except (ValueError, AttributeError):
                    message = "No JSON error details returned."
            raise ApiError(
                f"{provider} HTTP {error.code}: {message[:500]}",
                retryable=error.code in RETRYABLE_STATUS,
                kind="rate_limit" if error.code == 429 else None,
                status=error.code, retry_after=(error.headers or {}).get("Retry-After"),
            ) from None
        except (OSError, http.client.HTTPException) as error:
            reason = error.reason if isinstance(error, urllib.error.URLError) else error
            code = getattr(reason, "winerror", None) or getattr(reason, "errno", None)
            detail = type(reason).__name__ if isinstance(reason, BaseException) else type(error).__name__
            if code is not None:
                detail = f"{detail} ({code})"
            raise ApiError(f"{provider} connection failed: {detail}.", retryable=True, kind="connection") from None
        except ValueError:
            raise ApiError(f"{provider} returned an invalid response envelope.", retryable=True) from None
        error = body.get("error") if isinstance(body, dict) else None
        if error:
            code = str(error.get("code")) if isinstance(error, dict) else ""
            message = str(error).replace(self._api_key, "[REDACTED]")
            kind = {
                "429": "rate_limit",
                "rate_limit_exceeded": "rate_limit",
                "gateway_concurrency_limit": "rate_limit",
                "upstream_stream_truncated": "connection",
            }.get(code)
            raise ApiError(
                f"{provider} completion error: {message[:500]}",
                retryable=code in {str(status) for status in RETRYABLE_STATUS}
                or kind is not None or code == "server_error",
                kind=kind,
                status=int(code) if len(code) == 3 and code.isdecimal() else None,
            )
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ApiError(f"{provider} response is missing the expected choice.", retryable=True) from None

        provider_model = body.get("model")
        usage = body.get("usage") or {}
        if deepseek:
            if provider_model != config.model:
                raise ApiError(
                    f"{provider} returned model {provider_model!r}; expected {config.model}.",
                    retryable=provider_model == config.request_model,
                )
            details = usage.get("completion_tokens_details") or {}
            reasoning_tokens = details.get("reasoning_tokens")
            if reasoning_tokens is None:
                reasoning_tokens = usage.get("reasoning_tokens")
                if reasoning_tokens is not None:
                    usage["completion_tokens_details"] = {**details, "reasoning_tokens": reasoning_tokens}
            if type(reasoning_tokens) is int and reasoning_tokens > config.thinking_budget:
                raise ApiError(
                    f"{provider} reported {reasoning_tokens} reasoning tokens against a budget of {config.thinking_budget}.",
                    retryable=False,
                )
        return content if isinstance(content, str) else "", {
            "request_id": body.get("id"),
            "provider_model": provider_model,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
        }


class Inference:
    def __init__(self, client: DashScope, *, capture_messages: bool = False):
        self.client = client
        self.capture_messages = capture_messages
        self.calls: list[dict] = []

    def fork(self) -> "Inference":
        return Inference(self.client.fork(), capture_messages=self.capture_messages)

    def ask_claims(
        self, stage: str, system: str, user: str, visible: dict[str, str], *, prediction: bool = False,
    ) -> Claims:
        claims = self.ask(
            stage, system, user, CLAIM_DRAFT_SCHEMA,
            lambda value: validate_claims(value, visible, require_utility=False),
            prediction=prediction, retry_schema=CLAIM_DRAFT_RETRY_SCHEMA,
        )
        if prediction:
            claims.items = self.add_utility(claims.items)
        return claims

    def add_utility(self, items: list[dict]) -> list[dict]:
        user = json.dumps({"claims": [item["claim"] for item in items]}, ensure_ascii=False)
        labels = self.ask(
            "utility", UTILITY_PROMPT, user, UTILITY_SCHEMA,
            lambda value: validate_utility_response(value, len(items)),
        )
        return [dict(item, utility=label) for item, label in zip(items, labels, strict=True)]

    def ask(
        self, stage: str, system: str, user: str, schema: dict | None,
        validate: Callable[[Any], RESULT], *, prediction: bool = False, retry_schema: dict | None = None,
    ) -> RESULT:
        feedback = ""
        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user + feedback}]
            audit = {"stage": stage, "attempt": attempt, "prediction": prediction, "accepted": False}
            request_schema = retry_schema if feedback and retry_schema is not None else schema
            if feedback:
                audit["validation_retry"] = True
            if self.capture_messages:
                audit["messages"] = messages
            self.calls.append(audit)
            start = time.perf_counter()
            try:
                content, metadata = self.client.complete(messages, stage, request_schema)
                audit.update(metadata)
                if self.capture_messages or schema is None:
                    audit["answer"] = content
                if schema is None:
                    value = content.strip()
                else:
                    audit["json_parsed"] = False
                    value = json.loads(content, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
                    audit["json_parsed"] = True
                if metadata["finish_reason"] != "stop":
                    raise ValueError(f"The response ended with {metadata['finish_reason']}.")
                result = validate(value)
            except ApiError as error:
                if error.kind == "not_sent":
                    # Cancelled while waiting for a per-key permit, before any HTTP attempt.
                    self.calls.pop()
                    raise
                audit["error"] = str(error)
                if not error.retryable or attempt == max_attempts:
                    raise
            except ValueError as error:
                audit["error"] = str(error)
                answer_format = "plain-text" if schema is None else "JSON"
                feedback = f"\n\nThe previous answer was invalid. {error} Produce a fresh {answer_format} answer."
                if attempt == max_attempts:
                    raise ValueError(f"{stage} failed output validation: {error}") from None
            else:
                audit["accepted"] = True
                if isinstance(result, Claims):
                    audit.update(citations=result.citations, normalized_quotes=result.normalized_quotes)
                return result
            finally:
                audit["seconds"] = round(time.perf_counter() - start, 3)
            time.sleep(attempt)
        raise AssertionError("Unreachable retry state")
