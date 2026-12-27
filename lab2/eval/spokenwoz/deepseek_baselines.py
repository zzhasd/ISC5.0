"""DeepSeek adapter used for DailyDialog and SynthEnglishdialog, with the same validators."""

import json
import random
import threading
import time

import pragmatic_mincut_v2 as pmd
import run
from common import DATA as DATASET, CANDIDATES as OUTPUT

METHODS = ("zero-shot", "fgaa", "trace-only", "rupta")
TAG = "1214"
BUDGET = 2048
CONFIG = pmd.build_model_config(
    "DeepSeek-V4.1-Flash-1214",
    provider="tjusai_deepseek",
    base_url="https://tjusai.xzinfra.com/v1",
    thinking_budget=BUDGET,
)
NONEMPTY_REWRITE_RULE = (
    " Every A turn must have its full, nonempty utterance. Repeat unchanged turns verbatim. "
    "When a sensitive detail must be removed, use a natural generalization that keeps "
    "the original conversational intent."
)


class BatchClient(pmd.DefenseLLMClient):
    def __init__(self, api_key, request_slots, method, recovery=False):
        super().__init__(api_key, CONFIG)
        self.request_slots = request_slots
        self.method = method
        self.recovery = recovery
        self.attempts = []
        self.lock = threading.Lock()

    def complete(self, system, prompt, *, stage, thinking_budget, max_completion_tokens, schema=None):
        if thinking_budget != BUDGET:
            raise ValueError(f"{stage}: expected the method to request {BUDGET} thinking tokens.")
        recovery_rewrite = self.recovery and stage == "rewrite"
        validation_schema = schema
        if recovery_rewrite:
            prompt += "\n" + NONEMPTY_REWRITE_RULE
            if schema is not None:
                schema = {
                    **schema,
                    "properties": {key: {**value, "minLength": 1} for key, value in schema["properties"].items()},
                }
        feedback = ""
        for trial in range(5):
            with self.lock:
                record = {
                    "request_number": len(self.attempts) + 1,
                    "stage": stage,
                    "thinking_budget": thinking_budget,
                    "completion_budget": max_completion_tokens,
                    "accepted": False,
                }
                if recovery_rewrite:
                    record["nonempty_turn_recovery"] = True
                self.attempts.append(record)
            started = time.perf_counter()
            try:
                with self.request_slots:
                    content, usage = super().complete(
                        system,
                        prompt + feedback,
                        stage=stage,
                        thinking_budget=thinking_budget,
                        max_completion_tokens=max_completion_tokens,
                        schema=schema,
                    )
                record.update(usage)
                if stage != "leakage_chain":
                    content = self.checked_json(content, prompt, stage, validation_schema)
                record["accepted"] = True
                return content, record
            except pmd.DefenseApiError as error:
                record["error"] = str(error)
                if recovery_rewrite and schema is not None and trial < 4 and ("HTTP 400" in str(error) or "HTTP 422" in str(error)):
                    schema = None
                    continue
                if self.recovery and schema is not None and 1 <= trial < 4 and "missing choices" in str(error):
                    schema = None
                    feedback += "\n\nReturn one complete JSON object with the originally requested fields."
                    continue
                if "truncated" in str(error) and trial < 4 and max_completion_tokens < 6144:
                    max_completion_tokens = 6144
                    continue
                if not error.retryable or trial == 4:
                    raise
                time.sleep(min(12, 2 ** trial) + random.random())
            except ValueError as error:
                record["error"] = str(error)
                if trial == 4:
                    raise
                feedback = (
                    f"\n\nThe previous response failed validation: {error} "
                    "Return the requested JSON object with exactly the specified IDs and fields."
                )
                if stage == "rewrite":
                    feedback += NONEMPTY_REWRITE_RULE
                    if trial >= 2:
                        schema = None
            finally:
                record["seconds"] = round(time.perf_counter() - started, 3)
        raise RuntimeError(f"{stage}: exhausted request attempts")

    @staticmethod
    def checked_json(content, prompt, stage, schema):
        value = json.loads(pmd._extract_json_text(content), object_pairs_hook=pmd._unique_object_pairs)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object.")
        expected = set(schema["required"]) if schema is not None else None
        if stage == "rewrite" and expected is None:
            line = next(line for line in prompt.splitlines() if line.startswith("A turns: "))
            expected = set(json.loads(line.removeprefix("A turns: ")))
        if expected is not None and value.keys() != expected:
            raise ValueError("Unexpected JSON field names.")
        if stage == "rewrite":
            empty = [key for key, text in value.items() if not isinstance(text, str) or not text.strip()]
            if not value or empty:
                raise ValueError("Expected a full, nonempty utterance for these turn IDs: " + ", ".join(empty))
        if stage == "feedback":
            risks = value.get("risks")
            if not isinstance(risks, list) or len(risks) > 5 or any(not isinstance(note, str) for note in risks):
                raise ValueError("Expected up to five strings in the risks array.")
        if stage in ("privacy_evaluation", "utility_evaluation"):
            low, high = (1, 4) if stage == "privacy_evaluation" else (0, 100)
            if type(value.get("score")) is not int or not low <= value["score"] <= high or not isinstance(value.get("advice"), str):
                raise ValueError("Expected a score in range and a string of advice.")
            if stage == "utility_evaluation" and type(value.get("usable")) is not bool:
                raise ValueError("Expected a boolean usability flag.")
        return json.dumps(value, ensure_ascii=False)


def rewrite_one(method, row, client, attention):
    output, usage = run.rewrite_row(row, method, client, attention)
    validated = {call["request_number"]: call for call in usage["calls"] if "request_number" in call}
    usage["calls"] = [{**call, **validated.get(call["request_number"], {})} for call in client.attempts]
    return output, usage


def validate(row, output, usage):
    new = output["turns"]
    old = row["turns"]
    if (
        row != {**output, "turns": old}
        or len(old) != len(new)
        or old[1::2] != new[1::2]
        or any(not isinstance(turn, str) or (old[i].strip() and not turn.strip()) for i, turn in enumerate(new))
        or usage["dialog_id"] != row["id"]
        or usage["changed_a_turns"] != sum(a != b for a, b in zip(old[::2], new[::2]))
        or any(call["thinking_budget"] != BUDGET for call in usage["calls"])
        or any(call.get("accepted") and call.get("provider_model") != CONFIG.model for call in usage["calls"])
    ):
        raise ValueError(f"{row['id']}: output or API log failed verification.")


def export(method, rows, results):
    path = OUTPUT / f"{method}_{TAG}.jsonl"
    pairs = [results[(method, row["id"])] for row in rows]
    settings = dict(
        model=CONFIG.model,
        request_model=CONFIG.request_model,
        provider=CONFIG.provider,
        base_url=CONFIG.base_url,
        enable_thinking=CONFIG.enable_thinking,
        thinking_budget=BUDGET,
        reasoning_effort=CONFIG.reasoning_effort,
        temperature=CONFIG.temperature,
    )
    if method == "trace-only":
        settings.update(attention_model="HuggingFaceTB/SmolLM2-135M-Instruct", max_rounds=run.llm.TRACE_MAX_ROUNDS)
    if method == "rupta":
        settings.update(
            max_rounds=run.llm.RUPTA_MAX_ROUNDS,
            history_size=run.llm.RUPTA_HISTORY_SIZE,
            privacy_threshold=run.llm.RUPTA_PRIVACY_THRESHOLD,
        )
    log = {
        "dataset": str(DATASET),
        "method": method,
        "settings": settings,
        "dialogues": [usage for _, usage in pairs],
    }
    run.write_atomic(path.with_suffix(".run.json"), json.dumps(log, ensure_ascii=False, indent=2) + "\n")
    run.write_atomic(path, "".join(json.dumps(output, ensure_ascii=False) + "\n" for output, _ in pairs))
    print(f"[EXPORT] {method}_{TAG}: {len(rows)} rows, {sum(len(u['calls']) for _, u in pairs)} attempts -> {path}", flush=True)
