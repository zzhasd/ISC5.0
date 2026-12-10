"""Compare max thinking with and without a 1024-token budget on TJUSAI."""

import argparse
import getpass
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


URL = "https://tjusai.xzinfra.com/v1/chat/completions"
MODEL = "DeepSeek-V4.1-Flash"
EXPECTED_MODEL = "DeepSeek-V4.1-Flash-1017"
KEY_ENV = "TJUSAI_API_KEY"
THINKING_BUDGET = 1024
MAX_TOKENS = 1536
PROMPT = (
    "A permutation of 1,...,n is chosen uniformly from the permutations with no fixed "
    "points and at least one 2-cycle. For n=14, 15, 16, and 17, compute the exact "
    "conditional probability that it is even and has exactly two 3-cycles. Verify the "
    "cycle-counting formulas before doing the arithmetic. Give four reduced fractions "
    "in n order as your final answer."
)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_chunks(response):
    if response.headers.get_content_type() != "text/event-stream":
        yield json.load(response)
        return

    for line in response:
        if line.startswith(b"data:"):
            data = line.removeprefix(b"data:").strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)


def probe(key, budget):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "reasoning_effort": "max",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if budget is not None:
        payload["thinking_token_budget"] = budget

    request = Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    result = {"reasoning_effort": "max", "thinking_token_budget": budget, "max_tokens": MAX_TOKENS}
    usage = {}
    reasoning_chars = 0
    has_answer = False
    try:
        with build_opener(NoRedirect()).open(request, timeout=75) as response:
            result["http"] = response.status
            for chunk in read_chunks(response):
                if chunk.get("error"):
                    return {**result, "error": chunk["error"]}
                if chunk.get("model"):
                    result["model"] = chunk["model"]
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    message = choice.get("delta") or choice.get("message") or {}
                    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                    reasoning_chars += len(reasoning)
                    has_answer |= bool((message.get("content") or "").strip())
                    if choice.get("finish_reason"):
                        result["finish_reason"] = choice["finish_reason"]
    except HTTPError as error:
        with error:
            detail = error.read().decode("utf-8", errors="replace").strip()
        return {**result, "http": error.code, "error": detail}
    except (URLError, OSError, ValueError) as error:
        return {**result, "error": str(error)}

    details = usage.get("completion_tokens_details") or {}
    return {
        **result,
        "reasoning_tokens": details.get("reasoning_tokens", usage.get("reasoning_tokens")),
        "reasoning_chars": reasoning_chars,
        "completion_tokens": usage.get("completion_tokens"),
        "has_answer": has_answer,
    }


def emit(result, key):
    print(json.dumps(result, ensure_ascii=True).replace(key, "[REDACTED]"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    key = os.environ.get(KEY_ENV, "").strip()
    if not key and sys.stdin.isatty():
        key = getpass.getpass("TJUSAI API key: ").strip()
    if not key:
        parser.error(f"Set {KEY_ENV} or run in a terminal to enter the key.")

    print(f"Requesting {MODEL} with max reasoning, with and without a {THINKING_BUDGET}-token budget.", flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(probe, key, budget): budget for budget in (None, THINKING_BUDGET)}
        for future in as_completed(futures):
            result = future.result()
            results[futures[future]] = result
            emit(result, key)

    uncapped_tokens = results[None].get("reasoning_tokens")
    capped_tokens = results[THINKING_BUDGET].get("reasoning_tokens")
    if not all(result.get("model") == EXPECTED_MODEL for result in results.values()):
        verdict = "expected_model_not_confirmed"
    elif capped_tokens is not None and capped_tokens > THINKING_BUDGET:
        verdict = "budget_exceeded"
    elif uncapped_tokens is not None and uncapped_tokens > THINKING_BUDGET and capped_tokens == THINKING_BUDGET:
        verdict = "budget_observed_at_limit"
    else:
        verdict = "inconclusive"
    emit({"verdict": verdict}, key)
    return 0 if verdict == "budget_observed_at_limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
