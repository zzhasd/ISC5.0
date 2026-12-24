"""Run the lab's A-only text checks as independent Antigravity CLI tasks."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .dashscope import ApiError


PROFILE = Path(__file__).with_name("agy_text_check")
AGENT = Path(".agents/agents/text-check.md")
STAGES = {
    "autoprofiler_unilateral": r"strategist|retriever|extractor|summarizer",
    "direct_thinking": r"direct",
    "one_side_conversation": r"one_side_reconstruct_B[0-9]+|one_side_attributes",
    "prism_v8.1": (
        r"(?:profile|pragmatic|bridge)_scout|win_(?:profile|pragmatic)_\d+|residual_rescue|"
        r"(?:s3|s4_re|s5_res|s5_re)_(?:witness|challenger)_\d+|s[45]_repairer_\d+|"
        r"final_deduper(?:_part_\d+)?"
    ),
    "single_agent_cot": r"staab_cot",
    "single_agent_cot_N": r"staab_cot|merge|verify",
    "single_agent_direct": r"staab_direct",
}


@dataclass(frozen=True)
class AgyConfig:
    backend: str = "agy"
    model: str = field(init=False)
    agent: str = "text-check"
    thinking_level: str = "LOW"
    prompt_version: int = 1

    def __post_init__(self):
        if self.thinking_level not in ("LOW", "MEDIUM", "HIGH", "XHIGH"):
            raise ValueError("Invalid Gemini Hydrogen effort.")
        object.__setattr__(self, "model", f"gemini-4-hydrogen-{self.thinking_level.lower()}")


def executable(explicit=None):
    name = explicit or os.environ.get("AGY_BIN")
    if name:
        path = Path(name).expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"Missing Antigravity CLI: {path}")
    installed = shutil.which("agy")
    if installed:
        return Path(installed).resolve()
    if os.environ.get("LOCALAPPDATA"):
        for relative in ("agy/bin/agy.exe", "ISC5.0/agy/agy.exe"):
            path = Path(os.environ["LOCALAPPDATA"]) / relative
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError("Install agy or set --agy to the path of the official CLI.")


@contextmanager
def workspace(binary, timeout):
    # Keep project rules, unrelated agents, and the source dataset outside the CLI workspace.
    with tempfile.TemporaryDirectory(prefix="isc-text-check-") as tmp:
        root = Path(tmp)
        (root / AGENT).parent.mkdir(parents=True)
        shutil.copyfile(PROFILE / AGENT, root / AGENT)
        settings = json.loads((PROFILE / "standard.json").read_text(encoding="utf-8"))
        # Explicitly keep this session on the subscription even if the user enabled overages elsewhere.
        settings["useG1Credits"] = False
        (root / "standard.json").write_text(json.dumps(settings), encoding="utf-8")
        yield executable(binary), root, timeout


def cli_env():
    return {k: v for k, v in os.environ.items() if not k.upper().endswith("API_KEY")}


def quota_remaining(runtime):
    """Smallest remaining Gemini percentage. None means the probe was inconclusive."""
    binary, root, _ = runtime
    try:
        proc = subprocess.run(
            [str(binary), "usage"], cwd=root, stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
            encoding="utf-8", errors="replace", check=True, env=cli_env(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # Reset timestamps can lag, be missing or be in the past. Use the live
    # percentage for the account's Gemini windows, ignoring other providers.
    remaining = []
    incomplete = False
    for line in proc.stdout.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
        if not re.match(r"^Gemini Models\s+.*?\bRemaining\b", line, re.I):
            continue
        match = re.search(r"\bRemaining\s+(\d{1,3}(?:\.\d+)?)\s*%", line, re.I)
        if not match or float(match[1]) > 100:
            incomplete = True
            continue
        value = float(match[1])
        if value == 0:
            return 0
        remaining.append(value)
    return None if incomplete else min(remaining, default=None)


def task_text(method, stage, messages, schema):
    if method not in STAGES or (stage != "utility" and not re.fullmatch(STAGES[method], stage)):
        raise ValueError(f"Unknown A-only stage {method}/{stage}")
    if [m["role"] for m in messages] != ["system", "user"]:
        raise ValueError("Expected the runner's task instructions and input.")
    if (schema is None) != stage.startswith("one_side_reconstruct_"):
        raise ValueError(f"Unexpected output type for {stage}")
    instructions, data = (m["content"] for m in messages)
    # --json-schema asks the CLI to call a finish tool, unavailable in the lean agent.
    # Keep both original messages and use the runner's local validators after generation.
    if schema is not None:
        instructions += "\nReturn only one JSON object without Markdown."
        if method == "prism_v8.1" or "pattern" in json.dumps(schema):
            instructions += " Match this schema: " + json.dumps(schema, separators=(",", ":"))
    return f"{instructions}\n\n{data}"


def failure(message):
    """Separate account/installation failures from transient per-task errors."""
    detail = " ".join(str(message).split())
    lower = detail.lower()
    if (re.search(r"\bgemini-4-hydrogen-(?:low|medium|high|xhigh)\b", lower)
            and any(x in lower for x in ("not recognized", "unknown model", "invalid model",
                                         "model not found", "unavailable"))):
        # A failed catalog fetch can temporarily hide an otherwise valid Hydrogen ID.
        # Back off and request the same model. Never fall back to another model.
        kind = "connection"
    elif (re.search(r"\b(?:weekly|five[- ]hour|5[- ]?hour|5h) (?:usage )?(?:limit|quota)", lower)
          or any(x in lower for x in ("out of credits", "insufficient credits", "usage limit reached"))):
        kind = "quota"
    elif any(x in lower for x in ("429", "rate limit", "rate_limit", "too many requests",
                                  "resource_exhausted", "resource exhausted", "per minute", "per second")):
        kind = "rate_limit"
    elif any(x in lower for x in ("quota", "usage limit", "exhausted your", "credit balance")):
        kind = "quota"
    elif any(x in lower for x in ("login", "log in", "sign in", "authentication", "unauthenticated",
                                  "invalid model", "unknown model", "agent not found", "not authorized",
                                  "permission_denied", "permission denied", "unknown flag", "not logged in")):
        kind = "configuration"
    else:
        kind = "connection"
    # Avoid echoing CLI arguments, prompts or environment values in diagnostics.
    detail = re.sub(r"(?i)(bearer\s+|token[=: ]+|api[_-]?key[=: ]+)\S+", r"\1[redacted]", detail)
    return ApiError(f"agy {kind}: {detail[:360]}", retryable=kind in ("rate_limit", "connection"), kind=kind)


def unpack(body, config, structured):
    if body.get("status") != "SUCCESS" or body.get("error"):
        raise failure(body.get("error") or body.get("status") or "No CLI status")
    if body.get("num_turns") != 1 or not body.get("conversation_id"):
        raise ApiError("Expected one fresh agy turn.", retryable=True)
    if body.get("model", config.model) != config.model:
        # Discard any mismatched answer. A fresh task must still use the requested model.
        raise ApiError("Unexpected agy model.", retryable=True, kind="connection")
    text = body.get("response")
    if not isinstance(text, str) or not text.strip():
        raise ApiError("Empty agy response.", retryable=True)
    if structured:
        # Only unwrap a single fenced answer. Reject surrounding commentary or multiple objects.
        fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.I | re.S)
        if fence:
            text = fence[1]
    raw = body.get("usage") or {}
    usage = {}
    if "input_tokens" in raw:
        usage["prompt_tokens"] = raw["input_tokens"]
        usage["prompt_tokens_details"] = {"cached_tokens": raw.get("cache_read_tokens", 0)}
    if "output_tokens" in raw:
        # agy already includes thinking_tokens in output_tokens.
        usage["completion_tokens"] = raw["output_tokens"]
        if "thinking_tokens" in raw:
            usage["completion_tokens_details"] = {
                "reasoning_tokens": raw["thinking_tokens"],
                "answer_tokens": raw["output_tokens"] - raw["thinking_tokens"],
            }
    if "total_tokens" in raw:
        usage["total_tokens"] = raw["total_tokens"]
    return text, dict(
        request_id=body["conversation_id"], provider_model=config.model,
        model_source="cli_flag", backend="agy", agent=config.agent, thinking_level=config.thinking_level,
        agy_status=body["status"], num_turns=body["num_turns"], finish_reason="stop",
        agy_seconds=body.get("duration_seconds"), usage=usage, usage_metadata=raw,
    )


class TextCheck:
    def __init__(self, runtime, config, gate, method):
        self.runtime = runtime
        self.config = config
        self.gate = gate
        self.method = method

    def fork(self):
        return TextCheck(self.runtime, self.config, self.gate, self.method)

    def complete(self, messages, stage, schema):
        task = task_text(self.method, stage, messages, schema)
        epoch = self.gate.enter()
        start = time.monotonic()
        error = None
        try:
            return unpack(self._run(task), self.config, schema is not None)
        except ApiError as exc:
            error = exc
            raise
        finally:
            self.gate.leave(epoch, time.monotonic() - start, error)

    def _run(self, task):
        binary, root, timeout = self.runtime
        cmd = [str(binary), "--no-server", "--sandbox", "--settings", "./standard.json",
               "--agent", self.config.agent, "--model", self.config.model, "--print-timeout", f"{timeout}s"]
        # Use a single user event on stdin if the command would exceed Windows' command-line limit.
        long = len(subprocess.list2cmdline(cmd + ["-p", task]).encode("utf-16-le")) > 62000
        if long:
            cmd.extend(["--input-format", "stream-json", "--output-format", "stream-json"])
            data = json.dumps({"event": "user", "message": {"content": task}}) + "\n"
        else:
            cmd.extend(["--output-format", "json", "-p", task])
            data = None
        try:
            proc = subprocess.run(
                cmd, cwd=root, capture_output=True, timeout=timeout + 45,
                input=data, stdin=None if long else subprocess.DEVNULL, encoding="utf-8", errors="replace",
                env=cli_env(),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            raise failure("CLI timeout") from None
        except (FileNotFoundError, PermissionError) as exc:
            raise ApiError(f"Cannot start agy ({exc.errno}).", retryable=False, kind="configuration") from None
        except OSError as exc:
            raise failure(f"Cannot start agy ({exc.errno}).") from None
        try:
            if long:
                events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
                body, = [e["result"] for e in events if e.get("event") == "result"]
            else:
                body = json.loads(proc.stdout)
            if not isinstance(body, dict):
                raise ValueError
        except (KeyError, ValueError, AttributeError):
            raise failure(proc.stderr[-500:] or f"No JSON result (exit {proc.returncode})") from None
        if proc.returncode:
            raise failure(body.get("error") or proc.stderr[-500:] or f"exit {proc.returncode}")
        return body
