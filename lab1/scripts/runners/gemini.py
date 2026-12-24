"""Gemini generateContent adapter for the existing Inference stage validators."""

import http.client
import json
import time
from dataclasses import dataclass
from urllib.error import HTTPError
from urllib.request import Request, build_opener

from .dashscope import ApiError, RETRYABLE_STATUS, _NoRedirect


@dataclass(frozen=True)
class GeminiConfig:
    model: str = "gemini-4-hydrogen"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    thinking_level: str = "MEDIUM"
    max_output_tokens: int = 1024
    temperature: float = 0.0


def payload(config, messages, schema):
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected one system and one user message.")
    generation = {
        "thinkingConfig": {"thinkingLevel": config.thinking_level},
        "maxOutputTokens": config.max_output_tokens,
        "temperature": config.temperature,
    }
    if schema is not None:
        generation.update(responseMimeType="application/json", responseJsonSchema=schema)
    return {
        "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
        "contents": [{"role": "user", "parts": [{"text": messages[1]["content"]}]}],
        "generationConfig": generation,
    }


def unpack(body, config):
    """Keep only the visible reply. Count thoughts in completion tokens, as in the other runs."""
    version = body.get("modelVersion")
    candidate = (body.get("candidates") or [{}])[0]
    reason = candidate.get("finishReason") or body.get("promptFeedback", {}).get("blockReason")
    if not reason:
        raise ApiError("Gemini missing finish reason.", retryable=True)
    if version != config.model and not (version or "").startswith(config.model + "-"):
        raise ApiError(f"Unexpected Gemini model version {version!r}.", retryable=False)
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raw = body.get("usageMetadata") or {}
    usage = {}
    if "promptTokenCount" in raw:
        usage["prompt_tokens"] = raw["promptTokenCount"]
        usage["prompt_tokens_details"] = {"cached_tokens": raw.get("cachedContentTokenCount", 0)}
    if "candidatesTokenCount" in raw or "thoughtsTokenCount" in raw:
        thinking = raw.get("thoughtsTokenCount", 0)
        visible = raw.get("candidatesTokenCount", 0)
        usage["completion_tokens"] = visible + thinking
        usage["completion_tokens_details"] = {"reasoning_tokens": thinking, "answer_tokens": visible}
    if "totalTokenCount" in raw:
        usage["total_tokens"] = raw["totalTokenCount"]
    return text, {
        "request_id": body.get("responseId"), "provider_model": config.model, "model_version": version,
        "finish_reason": {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, reason),
        "gemini_finish_reason": reason, "usage": usage, "usage_metadata": raw,
        "thinking_level": config.thinking_level, "max_output_tokens": config.max_output_tokens,
    }


class Gemini:
    def __init__(self, key, config, gate):
        self._key = key
        self.config = config
        self.gate = gate
        self._opener = build_opener(_NoRedirect())

    def fork(self):
        return Gemini(self._key, self.config, self.gate)

    def complete(self, messages, stage, schema):
        config = self.config
        request = Request(
            f"{config.base_url}/models/{config.model}:generateContent",
            data=json.dumps(payload(config, messages, schema), ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("x-goog-api-key", self._key)
        epoch = self.gate.enter()
        start = time.monotonic()
        failure = None
        try:
            try:
                with self._opener.open(request, timeout=120) as response:
                    body = json.load(response)
            except HTTPError as exc:
                with exc:
                    try:
                        error = json.load(exc)["error"]
                        detail = str(error["message"]).replace(self._key, "[redacted]")[:400]
                    except (ValueError, TypeError, KeyError):
                        detail = "No JSON error message."
                fatal = exc.code in (401, 403, 404) or "API key not valid" in detail
                raise ApiError(
                    f"Gemini HTTP {exc.code}: {detail}", retryable=exc.code in RETRYABLE_STATUS,
                    kind="credentials_or_model" if fatal else "rate_limit" if exc.code == 429 else None,
                ) from None
            except (OSError, http.client.HTTPException) as exc:
                reason = getattr(exc, "reason", exc)
                raise ApiError(f"Gemini connection failed: {type(reason).__name__} "
                               f"({getattr(reason, 'errno', None)})", retryable=True, kind="connection") from None
            except ValueError:
                raise ApiError("Invalid Gemini response envelope.", retryable=True) from None
            return unpack(body, config)
        except ApiError as exc:
            # A request-specific rejection must not close the shared gate for other tasks.
            if exc.retryable or exc.kind == "credentials_or_model":
                failure = exc
            raise
        finally:
            self.gate.leave(epoch, time.monotonic() - start, failure)
