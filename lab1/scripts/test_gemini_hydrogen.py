"""Smoke-test Gemini Hydrogen with GEMINI_API_KEY or a hidden terminal prompt.

Run with --mode compare to check the two REST APIs sequentially. Each line is
one result. Use --mode stress for a bounded counterexample test. A single
response below the requested budget cannot prove a hard limit.
"""

import argparse
import getpass
import json
import os
import random
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE = "https://generativelanguage.googleapis.com"
MODEL = "gemini-4-hydrogen"
COMPARISON = ("basic", "budget", "capped", "generate-budget")
STRESS_PROMPT = (
    "How many distinct strings can be made from all the letters of AAABBBCCCDD "
    "if adjacent letters must differ, no substring is ABC or BCD, "
    "and the first A precedes the first C? Return only the final integer."
)


def build_request(mode, prompt, tokens, level):
    if mode in ("generate-budget", "generate-capped", "stress"):
        config = {"thinkingConfig": {"thinkingBudget": tokens}}
        if mode == "generate-capped":
            config = {"thinkingConfig": {"thinkingLevel": level.upper()}, "maxOutputTokens": tokens}
        if mode == "stress":
            prompt = STRESS_PROMPT
            # Allow room to observe an overshoot while limiting the cost of this test.
            config["maxOutputTokens"] = tokens + 512
        return f"models/{MODEL}:generateContent", {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }

    # Reproduce the original curl body exactly in basic mode only.
    body = {"model": MODEL, "input": prompt}
    if mode != "basic":
        body["store"] = False
    if mode == "budget":
        # Probe this field independently, without also setting thinking_level.
        body["generation_config"] = {"thinking_budget": tokens}
    elif mode in ("capped", "stable"):
        # This ceiling covers BOTH reasoning and the visible reply.
        body["generation_config"] = {"thinking_level": level, "max_output_tokens": tokens}
    return "interactions", body


def summarize(data, endpoint):
    if endpoint == "interactions":
        parts = [
            part for step in data.get("steps", []) if step.get("type") == "model_output"
            for part in step.get("content", [])
        ]
        parts = parts or data.get("outputs", [])
        text = "".join(p["text"] for p in parts if p.get("type") == "text")
        usage = data.get("usage", {})
        status = data.get("status")
        model = data.get("model")
    else:
        candidate = (data.get("candidates") or [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata", {})
        status = candidate.get("finishReason") or data.get("promptFeedback", {}).get("blockReason")
        model = data.get("modelVersion")
    return {
        "model": model, "status": status, "answer": text.strip(),
        "input_tokens": usage.get("total_input_tokens", usage.get("promptTokenCount")),
        "thinking_tokens": usage.get("total_thought_tokens", usage.get("thoughtsTokenCount")),
        "answer_tokens": usage.get("total_output_tokens", usage.get("candidatesTokenCount")),
        "total_tokens": usage.get("total_tokens", usage.get("totalTokenCount")),
        "ok": status in ("completed", "STOP") and bool(text.strip()),
    }


def run_once(mode, args, key):
    endpoint, body = build_request(mode, args.prompt, args.tokens, args.level)
    version = "v1" if mode == "stable" else "v1beta"
    req = Request(f"{BASE}/{version}/{endpoint}", data=json.dumps(body).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    req.add_unredirected_header("x-goog-api-key", key)
    result = {"mode": mode, "endpoint": f"{version}/{endpoint}", "ok": False,
              "config": body.get("generation_config", body.get("generationConfig", {}))}
    start = time.monotonic()
    try:
        with urlopen(req, timeout=60) as response:
            result["http"] = response.status
            result.update(summarize(json.load(response), endpoint))
            if mode in ("budget", "generate-budget", "stress") and result["thinking_tokens"] is not None:
                result["thinking_over_budget"] = result["thinking_tokens"] > args.tokens
    except HTTPError as exc:
        result["http"] = exc.code
        try:
            error = json.loads(exc.read()).get("error", {})
            result["status"] = error.get("status")
            result["error"] = error.get("message", exc.reason)[:500]
        except (ValueError, AttributeError):
            result["error"] = exc.reason
    except (URLError, OSError, ValueError) as exc:
        result["error"] = str(exc)[:500]
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", nargs="+", default=["generate-capped"],
                        choices=(*COMPARISON, "generate-capped", "stress", "stable", "compare"),
                        help="basic uses the original Interactions body (default server storage). "
                             "budget and capped use stateless Interactions, stable tries capped on v1. "
                             "generate-budget and generate-capped (default) use generateContent. "
                             "stress uses its own counting prompt.")
    parser.add_argument("--tokens", type=int, default=1024, help="token limit for the selected probe")
    parser.add_argument("--level", choices=("low", "medium", "high", "xhigh"), default="medium",
                        help="reasoning effort for capped, stable and generate-capped")
    parser.add_argument("--retries", type=int, choices=range(4), default=2,
                        help="retries per mode on HTTP 503 only (default: 2)")
    parser.add_argument("--prompt", default="Explain how AI works in a few words")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if "compare" in args.mode and len(args.mode) != 1:
        parser.error("Use --mode compare by itself")

    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass("Gemini API key (hidden): ").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        parser.error("Set GEMINI_API_KEY or paste the key at the hidden terminal prompt.")

    success = True
    compare = args.mode == ["compare"]
    for mode in COMPARISON if compare else args.mode:
        for attempt in range(args.retries + 1):
            result = run_once(mode, args, key)
            result["attempt"] = attempt + 1
            print(json.dumps(result, ensure_ascii=False).replace(key, "[redacted]"), flush=True)
            if result.get("http") != 503 or attempt == args.retries:
                break
            time.sleep(3 * 2**attempt + random.random())
        if not result["ok"] or result.get("thinking_over_budget"):
            # A rejected numeric parameter is useful evidence in a comparison.
            if compare and mode in ("budget", "generate-budget") and result.get("http") == 400:
                continue
            success = False
            if result.get("http") not in (200, 400, 503):
                break
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
