"""Shared Alibaba Model Studio client and per-stage validation retries."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .schema3 import CLAIM_DRAFT_RETRY_SCHEMA, CLAIM_DRAFT_SCHEMA, Claims, validate_claims
from .utility import UTILITY_PROMPT, UTILITY_SCHEMA, validate_utility_response


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
RESULT = TypeVar("RESULT")


@dataclass(frozen=True)
class ModelConfig:
    model: str = "qwen3.8-flash"
    base_url: str = DEFAULT_BASE_URL
    enable_thinking: bool = True
    thinking_budget: int = 1024
    max_tokens: int = 8192
    temperature: float = 0.0


class ApiError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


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
        payload = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "enable_thinking": config.enable_thinking,
            "thinking_budget": config.thinking_budget,
            "max_tokens": config.max_tokens,
        }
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
                body = json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                try:
                    detail = json.load(error)
                    message = str(detail.get("error", detail)).replace(self._api_key, "[REDACTED]")
                except (ValueError, AttributeError):
                    message = "No JSON error details returned."
            raise ApiError(
                f"DashScope HTTP {error.code}: {message[:500]}",
                retryable=error.code in {408, 429, 500, 502, 503, 504},
            ) from None
        except OSError as error:
            raise ApiError(f"DashScope connection failed: {type(error).__name__}.", retryable=True) from None
        except ValueError:
            raise ApiError("DashScope returned an invalid response envelope.", retryable=True) from None
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str):
                content = ""
            return content, {
                "request_id": body.get("id"),
                "provider_model": body.get("model"),
                "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage", {}),
            }
        except (KeyError, IndexError, TypeError):
            raise ApiError("DashScope response is missing the expected choice.", retryable=True) from None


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
