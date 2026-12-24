"""XDefense-v5 / CP-HyperCut. Only A turns enter the defense.

Run from the repository root:
  python lab2/XDefense-v5.py --nli-dir lab2/.cache/deberta-v3-nli --save-trace
  python lab2/XDefense-v5.py --no-nli --limit 5 --key-stdin

Uses the PMD-v5 transport, lexical guards, entity broadcast and privacy exemption.
Supply a local Hugging Face sequence classifier with an entailment label. No weights
are downloaded. Without a model the explicitly logged structural baseline cannot
split OR proofs by entailment or authorize any fidelity restoration.

Optional offline training data (never inferred from the evaluation set):
  --utility-dev DIR     Lab 2 cases.jsonl + reference_units.jsonl, first 50 dialogues
  --calibration FILE    JSONL: {"dialog_id":"d1","split":"fit","supported":true,
                         "features":{...}}. Copy "features" from traced hyperedges.
                         Use split "calibration" for independent held-out dialogues.
The conformal score ranks a claim against held-out false claims. It is not a
posterior probability or a guarantee about privacy after an LLM rewrite.
"""

import argparse
import getpass
from importlib import import_module
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import warnings
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

if __package__:
    from . import pragmatic_mincut_v5 as pm
else:
    try:
        import pragmatic_mincut_v5 as pm
    except ModuleNotFoundError:
        from lab2 import pragmatic_mincut_v5 as pm


# Load the original v2 prompts, response schema and linguistic guards from
# their source, including when launched via python -m or importlib.
v2 = import_module((pm.__package__ + "." if pm.__package__ else "") + "XDefense-v2")
LAB = Path(__file__).resolve().parent
FRAMEWORK = "x_defense_v5"
VERSION = "5.0.0"
DefenseModelConfig = pm.DefenseModelConfig
DefenseLLMClient = pm.DefenseLLMClient
DefenseApiError = pm.DefenseApiError
CompletionBackend = pm.CompletionBackend
create_llm_client = pm.create_llm_client
build_model_config = pm.build_model_config
DEFAULT_QWEN_MODEL = pm.DEFAULT_QWEN_MODEL
PRIVACY_AWARE_ARBITER_SYSTEM = pm.PRIVACY_AWARE_ARBITER_SYSTEM
OPS = pm.PRAGMATIC_OPS
STRIP, DECOUPLE, REFRAME, EXCISE = OPS
TIERS = pm.RISK_TIERS
EPS = 1e-5


@dataclass(frozen=True)
class XDefenseV5Config:
    # Ordered V1, V2, V3, and ordered as OPS above.
    beta: float = 1.5
    confidence_floor: float = 0.60
    alpha: tuple[float, ...] = (0.30, 0.15, 0.05)
    tier_weights: tuple[float, ...] = (1.0, 2.0, 4.0)
    rho: tuple[float, ...] = (0.96, 0.97, 0.985, 1.0)
    gamma: float = 0.4
    tau_solo: float = 0.80
    tau_mono: float = 0.05
    min_noncut_retention: float = 0.45
    strict_hard: bool = False
    max_rounds: int = 3
    max_risks_per_round: int | None = None
    enable_entity_broadcast: bool = True
    enable_micro_repair: bool = True
    enable_fidelity_polish: bool = True
    enable_saturation_recovery: bool = True
    enable_privacy_aware_arbiter: bool = True
    single_pass_max_turns: int = 12
    single_pass_max_load: float = 360.0
    window_size: int = 10
    window_overlap: int = 2
    max_windows: int = 4
    truncation_ratio_threshold: float = 0.92
    thinking_budget: int = 2048
    arbiter_thinking_budget: int = 1024
    max_validation_attempts: int = 4
    enable_semantic_utility_guard: bool = True
    min_length_ratio: float = 0.42
    min_l1_noncut_retention: float = 0.85
    min_roberta_cosine: float = 0.60
    nli_dir: str | None = None
    nli_device: str = "cpu"
    entailment_id: int | None = None
    nli_batch_size: int = 16
    no_nli: bool = False
    utility_dev: str | None = None
    dev_limit: int = 50
    calibration: str | None = None

    def __post_init__(self):
        if not 0 <= self.confidence_floor <= 1:
            raise ValueError("confidence_floor must be in [0, 1]")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if len(self.alpha) != 3 or not 0 < self.alpha[2] <= self.alpha[1] <= self.alpha[0] < 1:
            raise ValueError("Expected 0 < alpha_V3 <= alpha_V2 <= alpha_V1 < 1")
        if len(self.rho) != 4 or not 0 < self.rho[0] <= self.rho[1] <= self.rho[2] <= self.rho[3] <= 1:
            raise ValueError("Expected four nondecreasing operator strengths in (0,1]")
        if len(self.tier_weights) != 3 or any(not math.isfinite(w) or w <= 0 for w in self.tier_weights):
            raise ValueError("Provide three positive tier weights")
        if not 0 < self.gamma < 1 or not 0 < self.tau_solo <= 1 or not 0 <= self.tau_mono <= 1:
            raise ValueError("Invalid gamma, tau_solo or tau_mono")
        if not 0 <= self.min_noncut_retention <= 1 or not 0 <= self.window_overlap < self.window_size:
            raise ValueError("Invalid noncut retention or window overlap")
        if min(self.max_rounds, self.nli_batch_size, self.dev_limit, self.max_validation_attempts) < 1:
            raise ValueError("Round, batch, development and retry limits must be positive")
        if self.max_risks_per_round is not None and self.max_risks_per_round < 1:
            raise ValueError("max_risks_per_round must be positive")
        if self.no_nli and (self.nli_dir or self.calibration):
            raise ValueError("NLI weights and edge calibration require NLI enabled")

    def risk_limit(self, n: int) -> int:
        return self.max_risks_per_round or max(6, math.ceil(0.75 * n))


@dataclass
class XDefenseV5Result:
    rewritten_turns: dict[str, str]
    calls: list[dict]
    stop_reason: str
    rounds_executed: int
    confirmed_vocatives: list[str]
    rounds_trace: list[dict]
    polish_trace: dict
    local_models: dict


class EntailmentScorer(Protocol):
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class LocalNLI:
    """Shared across dialogue workers. Score all overlapping context windows."""

    def __init__(self, path: Path, cfg: XDefenseV5Config):
        if not path.is_dir():
            raise ValueError(f"Missing local NLI directory: {path}")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.lock = threading.Lock()
        self.batch = cfg.nli_batch_size
        self.device = cfg.nli_device
        self.path = str(path.resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("Use a fast NLI tokenizer for overlapping premise windows")
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("Incomplete NLI checkpoint. A trained sequence classification head is required.")
        self.model.eval().to(self.device)
        labels = self.model.config.id2label
        idx = cfg.entailment_id
        if idx is None:
            matches = [int(i) for i, name in labels.items() if name.casefold() in ("entailment", "entails")]
            idx = matches[0] if len(matches) == 1 else None
        if idx is None or len(labels) < 2 or not 0 <= idx < len(labels):
            raise ValueError(f"Cannot identify entailment in {labels}. Set --entailment-id explicitly.")
        self.entailment_id = idx
        self.length = min(512, self.tokenizer.model_max_length,
                          getattr(self.model.config, "max_position_embeddings", 512))

    def score_pairs(self, pairs):
        scores = [0.0] * len(pairs)
        with self.lock, self.torch.inference_mode():
            for start in range(0, len(pairs), self.batch):
                premises, facts = zip(*pairs[start:start + self.batch])
                # Never truncate a hypothesis or silently drop the dialogue tail.
                max_fact = max(map(len, self.tokenizer(list(facts), add_special_tokens=False)["input_ids"]))
                room = self.length - max_fact - self.tokenizer.num_special_tokens_to_add(pair=True)
                if room < 2:
                    raise ValueError("NLI hypothesis exceeds the model's context")
                encoded = self.tokenizer(
                    list(premises), list(facts), truncation="only_first", max_length=self.length,
                    stride=min(64, room // 2), padding=True, return_tensors="pt",
                    return_overflowing_tokens=True,
                )
                owners = encoded.pop("overflow_to_sample_mapping").tolist()
                for i in range(0, len(owners), self.batch):
                    inputs = {k: v[i:i + self.batch].to(self.device) for k, v in encoded.items()}
                    logits = self.model(**inputs).logits.float()
                    prob = logits.softmax(dim=-1)[:, self.entailment_id].tolist()
                    for owner, p in zip(owners[i:i + self.batch], prob, strict=True):
                        if not math.isfinite(p):
                            raise ValueError("Non-finite NLI output")
                        scores[start + owner] = max(scores[start + owner], p)
        return scores


def _scores(nli: EntailmentScorer, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    unique = list(dict.fromkeys(pairs))
    if not unique:
        return {}
    result = dict(zip(unique, map(float, nli.score_pairs(unique)), strict=True))
    if any(not 0 <= p <= 1 for p in result.values()):
        raise ValueError("NLI must return one probability in [0,1] per premise and fact")
    return result


def _jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _ridge(x, y):
    """Unit L2 penalty, unpenalized intercept. All features are in [0,1]."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mean = x.mean(axis=0)
    centered = x - mean
    w = np.linalg.solve(centered.T @ centered + np.eye(x.shape[1]), centered.T @ (y - y.mean()))
    return np.r_[y.mean() - mean @ w, w]


def _predict(weights, x):
    return float(np.clip(weights[0] + np.dot(weights[1:], x), 0, 1))


# Token utility is learned from *offline* reference quotes, not hidden B turns at inference.
_NUMBER = re.compile(r"[$€£¥]?\s*(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?(?:[:/]\d+)*(?:\s*[%元块折])?")
_TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?(?:[:/]\d+)*|[a-z]+(?:['’][a-z]+)*|[\u4e00-\u9fff]", re.I)
_CLAUSE = re.compile(r"(?<!\d)[,;.!?，。！？；]|[,;.!?，。！？；](?!\d)")
_ZH_STOP = frozenset("的了和吗是有在我你您他她它们这一那也还又")


def _numbers(text):
    return [m.group().strip() for m in _NUMBER.finditer(text)]


def _number_key(num):
    return re.sub(r"[\s,]", "", num)


def _content(text):
    return [t.casefold() for t in _TOKEN.findall(text)
            if t.casefold() not in pm._EN_STOPWORDS and t not in _ZH_STOP]


def _token_features(text):
    """Yield token matches and local features, including tokens in mixed clauses."""
    matches = list(_TOKEN.finditer(text))
    bounds = [0, *(m.end() for m in _CLAUSE.finditer(text)), len(text) + 1]
    for idx, m in enumerate(matches):
        token = m.group()
        k = bisect_left(bounds, m.start() + 1)
        pre, post = text[bounds[k - 1]:m.start()], text[m.end():bounds[k]]
        yield m, [
            bool(_content(token)), token[0].isdigit(), token[0].isupper(),
            bool(pm._B_REFERENCE_RE.fullmatch(token)), bool(pm._A_SELF_CLAUSE_RE.search(token)),
            bool(pm._A_SELF_CLAUSE_RE.search(pre)), bool(pm._B_REFERENCE_RE.search(pre)),
            bool(pm._B_REFERENCE_RE.search(post)), bool(pm._POLITE_DIRECTIVE_RE.search(pre)),
            bool(pm._STARTS_INTERROGATIVE_RE.search(text)), idx / max(1, len(matches) - 1),
            bool(re.search(r"\byour\s*$|[你您]的$", pre, re.I)),
        ]


def fit_token_utility(directory: Path, limit=50):
    """Convert the first distinct Lab 2 development dialogues to token quote targets."""
    refs = {r["dialog_id"]: r["units"] for r in islice(_jsonl(directory / "reference_units.jsonl"), limit)}
    seen, x, y = set(), [], []
    for case in _jsonl(directory / "cases.jsonl"):
        did = case["dialog_id"]
        if did in seen or did not in refs:
            continue
        seen.add(did)
        quotes = defaultdict(list)
        for unit in refs[did]:
            tid = unit["turn_id"]
            start, end, _ = pm._locate_span(case["original_a"][tid], unit["quote"])
            if start >= 0:
                quotes[tid].append((start, end))
        for tid, text in case["original_a"].items():
            for token, features in _token_features(text):
                x.append(features)
                y.append(any(start <= token.start() < end for start, end in quotes[tid]))
        if len(seen) == len(refs):
            break
    if len(set(y)) < 2 or len(seen) != len(refs):
        raise ValueError("Need aligned development cases with both quoted and unquoted tokens")
    return _ridge(x, y), seen


EDGE_FEATURES = ("p_full", "vocative", "b_binding", "lexical", "distance", "multi_window")


class EdgeCalibrator:
    """Split-conformal negative-class ranks, with one maximum per calibration dialogue."""

    def __init__(self, path: Path):
        fit, holdout = [], defaultdict(list)
        self.ids = set()
        fit_ids = set()
        for row in _jsonl(path):
            did, label = row["dialog_id"], row["supported"]
            x = [float(row["features"][k]) for k in EDGE_FEATURES]
            if not did or type(label) is not bool or any(not 0 <= v <= 1 for v in x):
                raise ValueError("Invalid edge features, dialog_id or support label")
            self.ids.add(did)
            if row["split"] == "fit":
                fit_ids.add(did)
                fit.append((x, label))
            elif row["split"] == "calibration":
                holdout[did].append((x, label))
            else:
                raise ValueError("Expected split 'fit' or 'calibration'")
        if fit_ids.intersection(holdout) or len({label for _, label in fit}) != 2:
            raise ValueError("Use disjoint dialogue splits and both classes in the fit split")
        self.weights = _ridge(*zip(*fit))
        self.negatives = sorted(max(_predict(self.weights, x) for x, y in group if not y)
                                for group in holdout.values() if any(not y for _, y in group))
        if not self.negatives:
            raise ValueError("No held-out false edges for conformal ranking")

    def score(self, features):
        score = _predict(self.weights, [features[k] for k in EDGE_FEATURES])
        # Ties count against the claim. 1 - p_null is a rank, not P(supported).
        return score * bisect_left(self.negatives, score) / (len(self.negatives) + 1)


class LocalModels:
    """Read-only model bundle shared across all workers in a run."""

    def __init__(self, cfg, nli=None):
        self.nli = nli
        path = cfg.nli_dir or os.getenv("XDEFENSE_NLI_DIR")
        default = LAB / ".cache" / "deberta-v3-nli"
        if cfg.no_nli:
            self.nli = None
        elif nli is None and (path or default.is_dir()):
            self.nli = LocalNLI(Path(path) if path else default, cfg)
        elif nli is None:
            warnings.warn("No local NLI model. Structural ablation only, OR scoring and restoration disabled. "
                          "Use --nli-dir for CP-HyperCut.", stacklevel=2)
        if cfg.calibration and self.nli is None:
            raise ValueError("Edge calibration needs a local NLI model")
        self.calibrator = EdgeCalibrator(Path(cfg.calibration)) if cfg.calibration else None
        self.weights, self.dev_ids = fit_token_utility(Path(cfg.utility_dev), cfg.dev_limit) if cfg.utility_dev else (None, set())
        if self.calibrator:
            self.dev_ids.update(self.calibrator.ids)
        self.meta = {
            "nli": type(self.nli).__name__ if self.nli is not None else "structural_ablation",
            "path": getattr(self.nli, "path", None),
            "entailment_id": getattr(self.nli, "entailment_id", None),
            "utility": "ridge" if self.weights is not None else "token_footprint",
            "utility_weights": self.weights.tolist() if self.weights is not None else None,
            "confidence": "split_conformal" if self.calibrator else "uncalibrated",
            "edge_weights": self.calibrator.weights.tolist() if self.calibrator else None,
            "calibration_negatives": self.calibrator.negatives if self.calibrator else None,
        }


@dataclass
class ExposureNode:
    node_id: str
    turn_id: str
    span: str
    char_start: int
    char_end: int
    is_vocative_only: bool
    is_lexical_trigger: bool
    has_b_binding: bool
    costs: dict[str, float] = field(default_factory=dict)


@dataclass
class ExposureHyperedge:
    edge_id: str
    fact: str
    risk_tier: str
    necessary_node_ids: list[str]
    chain: str = ""
    sources: list[str] = field(default_factory=list)
    p_full: float | None = None
    p_solo: dict[str, float] = field(default_factory=dict)
    p_without: dict[str, float] = field(default_factory=dict)
    q: dict[str, float] = field(default_factory=dict)
    features: dict[str, float | None] = field(default_factory=dict)
    confidence: float = 1.0
    raw_confidence: float = 1.0
    kind: str = "direct"
    hard: bool = False
    no_goods: list[dict[str, str]] = field(default_factory=list)
    decayed: dict[str, int] = field(default_factory=dict)


def _clause_bounds(text, start, end):
    left, right = 0, len(text)
    for m in _CLAUSE.finditer(text):
        if m.end() <= start:
            left = m.end()
        if m.start() >= end:
            right = m.start()
            break
    return left, right


def _intersects(a, b):
    return a[0] < b[1] and b[0] < a[1]


class LocalUtilityAnalyzer:
    """Token-level footprint of an operation, including non-B parts of mixed clauses."""

    def __init__(self, text, weights=None):
        self.text = text
        self.tokens = []
        self.numbers = [m.span() for m in _NUMBER.finditer(text)]
        for token, features in _token_features(text):
            if weights is not None:
                mass = _predict(weights, features)
            else:
                mass = float(features[0] and not features[3])
            self.tokens.append((token.span(), mass))

    def costs(self, node: ExposureNode):
        span = node.char_start, node.char_end
        if node.is_vocative_only:
            remainder = self.text[:span[0]] + self.text[span[1]:]
            footprints = {STRIP if _TOKEN.search(remainder) else REFRAME: [span]}
        else:
            footprints = {}
            if node.is_lexical_trigger:
                footprints[STRIP] = [span]
            if pm._B_POSSESSIVE_RE.search(node.span) or pm._B_EVAL_PRED_RE.search(node.span):
                bindings = [(span[0] + m.start(), span[0] + m.end())
                            for m in pm._B_REFERENCE_RE.finditer(node.span)]
                if bindings:
                    footprints[DECOUPLE] = bindings
            footprints[REFRAME] = [span]
            footprints[EXCISE] = [_clause_bounds(self.text, *span)]

        total = sum(1 + mass for _, mass in self.tokens)
        costs = {}
        for op, regions in footprints.items():
            # A single edit has a fixed one-token overhead. Numeric payloads
            # are separate utility units even when a B pronoun shares a clause.
            affected = sum(1 + mass for bounds, mass in self.tokens
                           if any(_intersects(bounds, s) for s in regions))
            numbers = sum(any(_intersects(num, s) for s in regions) for num in self.numbers)
            costs[op] = (1 + affected) / (1 + total) + numbers / max(1, len(self.numbers))
        return costs


@dataclass
class Exposure(pm.RawExposure):
    chain: str = ""
    kind: str = "direct"


_EXPOSURE_ITEM = pm.EXPOSURE_SCAN_SCHEMA["properties"]["exposures"]["items"]
EXPOSURE_SCAN_SCHEMA = pm._obj_schema({
    "exposures": {"type": "array", "items": pm._obj_schema({
        **_EXPOSURE_ITEM["properties"], "chain": {"type": "string"},
        "kind": {"type": "string", "enum": list(v2.RISK_KINDS)},
    })},
})
_SCAN_FORMAT = """
Return JSON {"exposures":[{"fact":"B ...","tier":"V1|V2|V3","kind":"direct|presup|role|chain","chain":"brief evidence link",
"proof":[{"turn_id":"A1","span":"exact substring"}]}]} or {"exposures":[]}.
Use V3 for sensitive facts, V2 for a stable profile, identity, possession, role or family,
V1 for a transient event, reaction or plan. Include all tiers, prioritize V3 and V2.
Report minimal sufficient proof sets. Separate independent routes to the same fact.
Quote the smallest meaningful verbatim spans. Isolate vocatives. For a multi-span proof,
give a short (12-15 word) evidence summary linking the quoted clues to the fact.
For a direct clue use an empty chain. Never prescribe edits. Respect max_risks.
"""
EXPOSURE_SCAN_SYSTEM = pm.EXPOSURE_SCAN_SYSTEM.split("Output ")[0] + _SCAN_FORMAT
# Keep v2's independent role-frame and presupposition tests. Adapt just the
# tier names and output contract to exact spans for the hypergraph.
HYPOTHESIS_VERIFY_SYSTEM = (v2.HYPOTHESIS_VERIFY_SYSTEM.split("\nReturn ", 1)[0]
                            .replace("{max_risks}", "max_risks")
                            .replace("high", "V3").replace("medium", "V2").replace("low", "V1")
                            + _SCAN_FORMAT)


def _ground(text, span):
    if not isinstance(span, str) or not span.strip():
        raise ValueError("Proof span must be a nonempty substring")
    match = re.search(r"\s+".join(map(re.escape, span.split())), text, re.I)
    if match is None:
        raise ValueError("Quote each proof span verbatim from its specified A turn")
    return match.start(), match.end(), match.group()


def _validate_scan(obj, turns, source, limit):
    entries = obj.get("exposures")
    if not isinstance(entries, list) or len(entries) > limit:
        raise ValueError(f"Expected at most {limit} exposures")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("tier") not in TIERS:
            raise ValueError("An exposure needs a V1, V2 or V3 tier")
        fact, chain = entry.get("fact"), entry.get("chain", "")
        if not isinstance(fact, str) or not fact.strip() or not isinstance(chain, str):
            raise ValueError("Invalid fact or chain")
        if not isinstance(entry.get("proof"), list) or not entry["proof"]:
            raise ValueError("Every fact must have evidence")
        proof = {}
        for part in entry["proof"]:
            if not isinstance(part, dict) or part.get("turn_id") not in turns:
                raise ValueError("Unknown A turn in proof")
            tid = part["turn_id"]
            start, end, span = _ground(turns[tid], part.get("span"))
            proof[tid, start, end] = {"t": tid, "s": span, "char_start": start, "char_end": end}
        kind = entry.get("kind", "chain" if len(proof) > 1 else "direct")
        if kind not in v2.RISK_KINDS:
            raise ValueError("Unknown risk kind")
        result.append(Exposure(fact.strip(), entry["tier"], list(proof.values()), source, chain.strip(), kind))
    return result


def _scan(caller, turns, stage, *, cold=False, bridge=False):
    cfg = caller.config
    limit = cfg.risk_limit(len(turns))
    system = HYPOTHESIS_VERIFY_SYSTEM if cold else EXPOSURE_SCAN_SYSTEM
    if bridge:
        system += "\nFocus on distant cross-window bridges and missed independent high-value clues."
    return caller.ask_json(
        stage=stage, system=system,
        prompt=json.dumps({"max_risks": limit, "A_turns": turns}, ensure_ascii=False),
        schema=EXPOSURE_SCAN_SCHEMA,
        validate=lambda obj: _validate_scan(obj, turns, stage, limit),
        answer_budget=max(1024, 160 * limit),
    )


def _fact_key(fact):
    return " ".join(pm._tokenize_bilingual(fact))


def _discover(caller, turns, round_idx):
    cfg = caller.config
    windows = pm._plan_discovery_windows(turns, cfg)
    cold = round_idx > 1
    prefix = f"stage4_cold_audit_r{round_idx}" if cold else "stage1_exposure_scan"
    rows = []
    passes = []

    def scan(ids, name, bridge=False, verify=False):
        subset = {tid: turns[tid] for tid in ids}
        found, usage = _scan(caller, subset, name, cold=cold or verify, bridge=bridge)
        rows.extend(found)
        passes.append({"stage": name, "count": len(found), "limit": cfg.risk_limit(len(ids))})
        return found, pm._is_thinking_truncated(usage, cfg)

    for i, ids in enumerate(windows):
        name = prefix if len(windows) == 1 else f"{prefix}_win{i + 1}"
        found, truncated = scan(ids, name)
        if truncated and cfg.enable_saturation_recovery and len(ids) >= 3:
            seen = {p["t"] for e in found for p in e.proof}
            remaining = [t for t in ids if t not in seen]
            if not found:
                mid = len(ids) // 2
                scan(ids[:mid + 1], name + "_head")
                scan(ids[mid:], name + "_tail")
            elif remaining:
                scan(remaining, name + "_uncovered")
    if len(windows) > 1:
        scan(list(turns), prefix + "_bridge", bridge=True)
    if not rows and not cold:
        scan(list(turns), "stage1_role_recheck", verify=True)
    added = 0
    if cfg.enable_entity_broadcast:
        rows, added = pm._broadcast_confirmed_entities(rows, turns)
    return rows, {"passes": passes, "entity_broadcast_added": added}


def _vocative(span, text, start, end):
    if pm._is_vocative_only_span(span, text, start, end):
        return True
    # PMD-v5 requires a two-token remainder. Handle short greetings too.
    left, right = text[:start].rstrip(), text[end:].lstrip()
    if (left and left[-1] not in ",.!?，。！？") or (right and right[0] not in ",.!?，。！？"):
        return False
    clean = span.strip(" ,.!?，。！？")
    return bool(pm._HONORIFIC_FULL_RE.fullmatch(clean) or pm._ENDEARMENT_FULL_RE.fullmatch(clean)
                or (re.fullmatch(r"[A-Z][a-z]{1,18}", clean)
                    and clean.casefold() not in pm._NON_NAME_VOCATIVES))


def _compile(rows, turns, weights):
    utilities = {tid: LocalUtilityAnalyzer(text, weights) for tid, text in turns.items()}
    nodes, locations, edges = {}, {}, {}
    for row in rows:
        ids = []
        for p in row.proof:
            tid, span, start, end = p["t"], p["s"], p["char_start"], p["char_end"]
            loc = tid, start, end
            if loc not in locations:
                nid = f"n{len(nodes) + 1}"
                voc = _vocative(span, turns[tid], start, end)
                node = ExposureNode(
                    nid, tid, span, start, end, voc, pm._is_short_lexical_trigger(span, turns[tid]),
                    pm._has_b_binding_syntax(span, turns[tid], voc),
                )
                node.costs = utilities[tid].costs(node)
                nodes[nid] = node
                locations[loc] = nid
            ids.append(locations[loc])
        ids = sorted(set(ids), key=lambda i: (pm._turn_num(nodes[i].turn_id), nodes[i].char_start))
        # Never merge different hypotheses just because their cited spans coincide.
        key = _fact_key(row.fact), tuple(ids)
        if key not in edges:
            edges[key] = ExposureHyperedge("", row.fact, row.tier, ids, getattr(row, "chain", ""))
        edge = edges[key]
        if edge.kind != "role":
            edge.kind = getattr(row, "kind", edge.kind)
        edge.risk_tier = max(edge.risk_tier, row.tier, key=TIERS.index)
        if row.source not in edge.sources:
            edge.sources.append(row.source)
    return nodes, list(edges.values())


def _proof_text(nodes, ids):
    return "\n".join(f"A to B: {nodes[i].span}" for i in ids)


def _attribute(nodes, raw_edges, models, cfg):
    """Score each minimal proof, its leave-one-out subsets and its singletons."""
    pairs = []

    def key(ids, fact):
        return _proof_text(nodes, ids), fact

    def proof_edge(edge, ids):
        # Keep mutable per-edge probabilities and feedback independent across
        # OR children, including when a child later merges with a direct proof.
        return ExposureHyperedge("", edge.fact, edge.risk_tier, list(ids),
                                 edge.chain if len(ids) > 1 else "", list(edge.sources), kind=edge.kind)

    for edge in raw_edges:
        ids = edge.necessary_node_ids
        pairs.append(key(ids, edge.fact))
        if len(ids) > 1:
            for nid in ids:
                pairs.append(key([nid], edge.fact))
                pairs.append(key([i for i in ids if i != nid], edge.fact))
    nli = models.nli
    values = _scores(nli, pairs) if nli is not None else {}
    proposals, splits, extra = [], [], []
    for e in raw_edges:
        ids = e.necessary_node_ids
        solo = [i for i in ids if nli is not None and values[key([i], e.fact)] >= cfg.tau_solo]
        if len(ids) == 1 or not solo:
            proposals.append(proof_edge(e, ids))
            continue
        # Replace the redundant superedge. Keeping it as a mandatory AND would
        # make the LOO weights near zero exactly when several solos are strong.
        for i in solo:
            proposals.append(proof_edge(e, [i]))
        other = [i for i in ids if i not in solo]
        splits.append({"fact": e.fact, "original": ids, "solo": solo,
                       "p_full": values[key(ids, e.fact)],
                       "p_solo": {i: values[key([i], e.fact)] for i in ids}})
        if len(other) >= 2:
            # A second, independent conjunctive route may survive removing all solos.
            extra.append(proof_edge(e, other))
    more = []
    for e in extra:
        ids = e.necessary_node_ids
        more.append(key(ids, e.fact))
        more.extend(key([i for i in ids if i != j], e.fact) for j in ids)
    if more:
        values.update(_scores(nli, [p for p in more if p not in values]))
        proposals.extend(e for e in extra if values[key(e.necessary_node_ids, e.fact)] >= cfg.tau_solo)

    # Explicit addresses are individually mandatory even inside larger proofs.
    for e in raw_edges:
        for i in e.necessary_node_ids:
            if len(e.necessary_node_ids) > 1 and nodes[i].is_vocative_only:
                proposals.append(ExposureHyperedge("", f"B is addressed as {nodes[i].span}", "V2",
                                                    [i], sources=["vocative"]))
    merged = {}
    for e in proposals:
        signature = (_fact_key(e.fact), tuple(e.necessary_node_ids))
        if signature in merged:
            prev = merged[signature]
            prev.risk_tier = max(e.risk_tier, prev.risk_tier, key=TIERS.index)
            if e.kind == "role":
                prev.kind = e.kind
            prev.sources = list(dict.fromkeys(prev.sources + e.sources))
        else:
            merged[signature] = e
    if nli is not None:
        values.update(_scores(nli, [key(e.necessary_node_ids, e.fact) for e in merged.values()
                                    if key(e.necessary_node_ids, e.fact) not in values]))
    for idx, e in enumerate(merged.values(), 1):
        ids = e.necessary_node_ids
        e.edge_id = f"e{idx}"
        e.p_full = values.get(key(ids, e.fact))
        if nli is not None:
            e.p_solo = {i: values[key([i], e.fact)] for i in ids}
        for i in ids:
            if len(ids) == 1:
                # Removing the sole proof leaves no A evidence, regardless of model priors.
                q = 1.0
                e.p_without[i] = 0.0
            elif nli is None:
                # Structural ablation treats the scan's minimal AND set as necessary.
                q = 1.0
            else:
                e.p_without[i] = values[key([j for j in ids if j != i], e.fact)]
                q = (e.p_full - e.p_without[i]) / max(e.p_full, EPS)
            e.q[i] = max(EPS, min(1 - EPS, q))
        tids = [pm._turn_num(nodes[i].turn_id) for i in ids]
        gap = (max(tids) - min(tids)) / 2
        voc = any(nodes[i].is_vocative_only for i in ids)
        e.hard = e.risk_tier in ("V2", "V3") or (voc and len(ids) == 1)
        e.features = {
            "p_full": e.p_full,
            "vocative": float(voc),
            "b_binding": float(any(nodes[i].has_b_binding for i in ids)),
            "lexical": float(any(nodes[i].is_lexical_trigger for i in ids)),
            "distance": gap / (1 + gap),
            "multi_window": float(len(e.sources) > 1),
        }
        if models.calibrator is not None:
            e.raw_confidence = models.calibrator.score(e.features)
        elif e.p_full is not None:
            e.raw_confidence = e.p_full
        e.confidence = max(cfg.confidence_floor, e.raw_confidence)
    return list(merged.values()), splits


def _apply_feedback(nodes, edges, attempts, cfg):
    """Match a residual fact and its locations, never the round-local n1/n2 IDs."""
    for edge in edges:
        for tried in attempts.get(_fact_key(edge.fact), []):
            matched = {}
            for tid, span, op in tried:
                same_turn = [i for i in edge.necessary_node_ids if nodes[i].turn_id == tid]
                exact = [i for i in same_turn if _fact_key(nodes[i].span) == _fact_key(span)]
                # A second, disjoint clue on the same turn is a new route.
                old_tokens = set(_content(span))
                match = exact or [i for i in same_turn if old_tokens.intersection(_content(nodes[i].span))]
                if len(match) == 1:
                    i = match[0]
                    edge.q[i] = max(EPS, cfg.gamma * edge.q[i])
                    edge.decayed[i] = edge.decayed.get(i, 0) + 1
                    if op in nodes[i].costs:
                        matched[i] = op
            if matched and len(matched) == len(tried) and matched not in edge.no_goods:
                edge.no_goods.append(matched)


@dataclass
class MinCutPlan:
    selected_ops: dict[str, str]
    editable_turn_ids: list[str]
    locked_turn_ids: list[str]
    covered_edge_ids: list[str]
    uncovered_edge_ids: list[str]
    slack_edge_ids: list[str]
    infeasible_hard_edges: list[str]
    survival: dict[str, float]
    total_utility_cost: float
    objective: float
    solver: str
    residual_log_risk: dict[str, float] = field(default_factory=dict)
    infeasible_soft_edges: list[str] = field(default_factory=list)


def solve_mincut_plan(nodes: dict[str, ExposureNode], edges: list[ExposureHyperedge],
                      turns: dict[str, str], config: XDefenseV5Config | None = None) -> MinCutPlan:
    """Binary edits and continuous residual log risk, priced per target.

    For an unreachable target, require the strongest available operator on
    each supporting node. Keep the true deficit visible in the result.
    """
    cfg = config or XDefenseV5Config()
    if not edges:
        return MinCutPlan({}, [], list(turns), [], [], [], [], {}, 0, 0, "empty")

    choices = [(i, op) for i, n in nodes.items() for op in n.costs]
    by_node = defaultdict(dict)
    costs = []
    for col, (i, op) in enumerate(choices):
        by_node[i][op] = col
        costs.append(nodes[i].costs[op])
    size = len(choices) + len(edges)
    upper = np.ones(size)
    rows, cols, entries, lower, limits = [], [], [], [], []

    def add(coeffs, lb=-np.inf, ub=np.inf):
        for j, weight in coeffs.items():
            rows.append(len(lower))
            cols.append(j)
            entries.append(weight)
        lower.append(lb)
        limits.append(ub)

    for options in by_node.values():
        add({j: 1 for j in options.values()}, ub=1)

    deficits, soft_deficits = [], []
    mandatory = []
    for idx, e in enumerate(edges):
        tier = TIERS.index(e.risk_tier)
        target = -math.log(cfg.alpha[tier])
        z = len(choices) + idx
        # A completely unsatisfied soft edge still costs beta * weight * confidence.
        penalty = cfg.beta * cfg.tier_weights[tier] * max(cfg.confidence_floor, e.confidence)
        costs.append(penalty / target)
        hard = e.hard or e.risk_tier in ("V2", "V3") or (
            len(e.necessary_node_ids) == 1 and nodes[e.necessary_node_ids[0]].is_vocative_only)
        upper[z] = 0 if hard else target
        weights = {}
        capacity = 0.0
        for i in e.necessary_node_ids:
            options = by_node[i]
            for op, col in options.items():
                weights[col] = -math.log1p(-cfg.rho[OPS.index(op)] * e.q[i])
            capacity += max(weights[col] for col in options.values())
        if capacity + 1e-9 < target:
            if hard and cfg.strict_hard:
                raise ValueError(f"{e.edge_id}: unattainable hard chance constraint, best survival {math.exp(-capacity):.6g}")
            (deficits if hard else soft_deficits).append(e.edge_id)
            # A sum of near-zero weights can fall below solver tolerances.
            # Enforce the exact maximum via unit coefficients, allowing ties.
            for i in e.necessary_node_ids:
                options = by_node[i].values()
                best = max(weights[j] for j in options)
                if best > 0:
                    add({j: 1 for j in options if weights[j] == best}, lb=1)
        if not hard or e.edge_id not in deficits:
            add({**weights, z: 1}, lb=target)
        if hard:
            mandatory.append(e.edge_id)
        for previous in e.no_goods:
            # Hamming distance from the failed local assignment must be >= 1
            # unless all of a soft edge's protection is forgone.
            delta = {col: (-1 if previous.get(i) == op else 1)
                     for i in e.necessary_node_ids for op, col in by_node[i].items()}
            add({**delta, z: 1 / target}, lb=1 - len(previous))

    def optimize():
        matrix = coo_matrix((entries, (rows, cols)), shape=(len(lower), size)).tocsc()
        integer = np.arange(size) < len(choices)
        return milp(np.array(costs), integrality=integer, bounds=Bounds(0, upper),
                    constraints=LinearConstraint(matrix, lower, limits), options={"mip_rel_gap": 0.0})

    result = optimize()
    if result.status == 2 and any(e.no_goods for e in edges):
        # A no-good may conflict with a mandatory or maximum-capacity cut.
        # Remove only the affected edge's exclusions when possible.
        forced = set(mandatory + soft_deficits)
        release = forced if any(e.no_goods and e.edge_id in forced for e in edges) else {e.edge_id for e in edges}
        fallback = solve_mincut_plan(nodes, [replace(e, no_goods=[]) if e.edge_id in release else e
                                              for e in edges], turns, cfg)
        fallback.solver += "_no_good_conflict"
        return fallback
    if not result.success or result.x is None:
        raise RuntimeError(f"CP-HyperCut MILP failed: {result.message}")
    chosen = {i: op for col, (i, op) in enumerate(choices) if result.x[col] > 0.5}
    editable = {nodes[i].turn_id for i in chosen}
    survival, covered, uncovered, slack = {}, [], [], []
    residual = {}
    for e in edges:
        remaining = math.prod(1 - cfg.rho[OPS.index(chosen[i])] * e.q[i]
                              for i in e.necessary_node_ids if i in chosen)
        survival[e.edge_id] = remaining
        alpha = cfg.alpha[TIERS.index(e.risk_tier)]
        residual[e.edge_id] = max(0., math.log(max(remaining, 1e-300) / alpha))
        if remaining > alpha + 1e-8 and e.edge_id not in mandatory:
            slack.append(e.edge_id)
        if remaining <= cfg.alpha[TIERS.index(e.risk_tier)] + 1e-8:
            covered.append(e.edge_id)
        else:
            uncovered.append(e.edge_id)
            if e.edge_id in mandatory and e.edge_id not in deficits:
                raise RuntimeError(f"MILP violated a feasible mandatory constraint: {e.edge_id}")
    return MinCutPlan(chosen, [t for t in turns if t in editable], [t for t in turns if t not in editable],
                      covered, uncovered, slack, deficits, survival, sum(nodes[i].costs[op] for i, op in chosen.items()),
                      float(result.fun), "scipy_milp_max_protection" if deficits or soft_deficits else "scipy_milp",
                      residual, soft_deficits)


# Stage 3. The optimizer owns scope and per-span operators. The model realizes them.
NATURAL_SHIELDED_REWRITE_SYSTEM = v2.NATURAL_SHIELDED_REWRITE_SYSTEM
RESTORE_SYSTEM = v2.FIDELITY_POLISH_SYSTEM
TIER_NAMES = dict(zip(TIERS, ("low", "medium", "high")))


def _risks(tid, cuts):
    return [v2.DiagnosticRisk([tid, *c.get("linked_turns", [])], TIER_NAMES[c["tier"]],
                              c.get("kind", "direct"), [c["span"]], fact)
            for c in cuts for fact in c["break_facts"]]


def _vocative_only(sp):
    return all(c.get("vocative") and c["op"] == STRIP for c in sp["cuts"])


def _protected(original, cuts):
    """Remove sensitive ranges, not entire clauses, from the preservation target."""
    ranges, private_ranges = [], []
    for cut in cuts:
        start, end, _ = pm._locate_span(original, cut["span"])
        if start >= 0:
            # Preserve an independent public prefix if a proof quotes the
            # entire mixed clause. Do not put the B-bound noun in keep_anchors.
            binding = pm._B_REFERENCE_RE.search(original, start, end)
            if cut["op"] == DECOUPLE and binding and _NUMBER.search(original, start, binding.start()):
                ranges.append((binding.start(), end))
            else:
                ranges.append((start, end))
        fact_numbers = {_number_key(n).lstrip("$€£¥").rstrip("%元块折")
                        for fact in cut["break_facts"] for n in _numbers(fact)}
        if start == -1:
            continue
        for number in _NUMBER.finditer(original, start, end):
            value = number.group().strip()
            k = _number_key(value)
            directly_bound = re.search(
                r"(?:\byour\b[^,.;!?]{0,32}(?:\bis|\bwas|\bof|\bat|\bnumber)|"
                r"\byou(?:'re| are| owe| earn| paid| have)|[你您](?:的.{1,8}是|有|欠|赚))\s*$",
                original[start:number.start()], re.I,
            )
            if k.lstrip("$€£¥").rstrip("%元块折") in fact_numbers or cut["span"].strip() == value or directly_bound:
                private_ranges.append(number.span())
    numbers = [m.group().strip() for m in _NUMBER.finditer(original)
               if not any(_intersects(m.span(), bounds) for bounds in private_ranges)]
    fragments = []
    cursor = 0
    for start, end in sorted(ranges + private_ranges) + [(len(original), len(original))]:
        if start > cursor:
            fragments.extend(pm._CLAUSE_SPLIT_RE.split(original[cursor:start]))
        cursor = max(cursor, end)
    # Never feed a complete mixed B clause back as a mandatory anchor.
    anchors = []
    for fragment in fragments:
        for part in pm._B_REFERENCE_RE.split(fragment):
            part = part.strip(" \t,.;!?，。！？；")
            if _content(part):
                anchors.append(part)
    return anchors, numbers


def _spec(tid, original, current, cuts):
    anchors, numbers = _protected(original, cuts)
    return {
        "t": tid, "original": original, "current_text": current,
        "cuts": cuts, "op": max((c["op"] for c in cuts), key=OPS.index),
        "keep_anchors": anchors, "keep_numbers": numbers,
        "preserve_act": _act(original),
        "_tier": max((c["tier"] for c in cuts), key=TIERS.index),
    }


def _act(text):
    if pm._CHOICE_QUESTION_RE.search(text):
        return "choice_question"
    if re.search(r"[?？]", text) or pm._STARTS_INTERROGATIVE_RE.search(text.strip()):
        return "question"
    if pm._POLITE_DIRECTIVE_RE.search(text):
        return "request_directive"
    return "statement"


def _build_edit_specs(plan, nodes, edges, original, current, history):
    incoming = defaultdict(list)
    for i, op in plan.selected_ops.items():
        n = nodes[i]
        # Partially protected proofs still contribute instructions and feedback.
        related = [e for e in edges if i in e.necessary_node_ids]
        incoming[n.turn_id].append({
            "span": n.span, "op": op, "tier": max((e.risk_tier for e in related), key=TIERS.index),
            "vocative": n.is_vocative_only,
            "kind": "role" if any(e.kind == "role" for e in related) else related[0].kind,
            "strict": any(e.hard or e.decayed for e in related),
            "break_facts": list(dict.fromkeys(e.fact for e in related)),
            "chain": list(dict.fromkeys(e.chain for e in related if e.chain)),
            "linked_turns": sorted({nodes[j].turn_id for e in related for j in e.necessary_node_ids
                                    if nodes[j].turn_id != n.turn_id}, key=pm._turn_num),
        })
    specs = {}
    for tid in plan.editable_turn_ids:
        cuts = list(history.get(tid, []))
        cuts.extend(c for c in incoming[tid] if c not in cuts)
        specs[tid] = _spec(tid, original[tid], current[tid], cuts)
        specs[tid]["_prior"] = list(history.get(tid, []))
        specs[tid]["_original_turns"] = original
    return specs


def _rewrite(caller, stage, current, specs, *, restore=False):
    def validate(obj):
        out = obj.get("rewrites")
        if not isinstance(out, dict) or set(out) != set(specs):
            raise ValueError("Return exactly the requested IDs. Other turns are locked.")
        if not all(isinstance(v, str) for v in out.values()):
            raise ValueError("Each turn needs a string")
        # Let the hard gate isolate an empty turn for repair.
        return {tid: out[tid].strip() for tid in specs}

    targets = []
    for tid, sp in specs.items():
        item = {"turn_id": tid, "original": sp["original"], "keep_numbers": sp["keep_numbers"]}
        if restore:
            item.update(current_safe=sp["current_text"], flags=sp["flags"],
                        keep_broken=sp["keep_broken"], missing_numbers=sp["missing_numbers"],
                        note=sp["arbiter_note"])
        else:
            risks = _risks(tid, sp["cuts"])
            item.update(risks=[dict(tier=r.tier, kind=r.kind, clues=r.clues, fact=r.fact) for r in risks],
                        vocative_only=_vocative_only(sp),
                        must_keep_broken=list(dict.fromkeys(f for c in sp.get("_prior", []) for f in c["break_facts"])))
            if sp["current_text"] != sp["original"]:
                item["current"] = sp["current_text"]
            for risk, cut in zip(item["risks"], (c for c in sp["cuts"] for _ in c["break_facts"]), strict=True):
                risk["op"] = cut["op"]
                if cut.get("linked_turns"):
                    risk["linked_turns"] = cut["linked_turns"]
            if "issues" in sp:
                item.update(violations=sp["issues"], rejected=sp["previous_rejected_rewrite"],
                            note=sp["arbiter_note"])
        targets.append(item)
    system = RESTORE_SYSTEM if restore else NATURAL_SHIELDED_REWRITE_SYSTEM
    if stage.endswith("_repair"):
        system = v2.MICRO_REPAIR_SYSTEM
    rewrites, _ = caller.ask_json(
        stage=stage, system=system,
        prompt=json.dumps({"context": current, "targets": targets}, ensure_ascii=False),
        schema=v2._rewrite_map_schema(list(specs)), validate=validate,
        answer_budget=max(1024, sum(96 + math.ceil(len(sp["original"]) / 2) for sp in specs.values())),
    )
    return rewrites


def _arbiter(caller, stage, specs, candidates):
    if not candidates or not caller.config.enable_privacy_aware_arbiter:
        return {}
    items = []
    for tid, candidate in candidates.items():
        sp = specs[tid]
        items.append({"t": tid, "original": sp["original"], "candidate": candidate,
                      "authorized_privacy_cuts": sp["cuts"],
                      "protected_non_b_anchors": sp["keep_anchors"] + sp["keep_numbers"]})

    def validate(obj):
        flags = ("fabricated_or_reversed", "non_b_core_lost", "act_destroyed_or_hollow")
        checks = pm._validate_arbiter_checks(obj, list(candidates))
        if len(obj["checks"]) != len(checks) or any(
            type(item.get(k)) is not bool for item in obj["checks"] for k in flags
        ):
            raise ValueError("Expected one check with three boolean flags per candidate")
        return checks

    checks, _ = caller.ask_json(
        stage=stage, system=PRIVACY_AWARE_ARBITER_SYSTEM,
        prompt=json.dumps({"items": items}, ensure_ascii=False),
        schema=pm.PRIVACY_AWARE_ARBITER_SCHEMA, validate=validate,
        answer_budget=max(512, 110 * len(items)), thinking_budget_override=caller.config.arbiter_thinking_budget,
    )
    return checks


def _loss(spec, text):
    expected = Counter(_number_key(n) for n in spec["keep_numbers"])
    missing = list((expected - Counter(map(_number_key, _numbers(text)))).elements())
    tokens = Counter(t for anchor in spec["keep_anchors"] for t in _content(anchor))
    kept = tokens & Counter(_content(text))
    retention = kept.total() / tokens.total() if tokens else 1.0
    return {"missing_numbers": missing, "retention": retention}


def _gate(spec, candidate, cfg, gate):
    original, cuts = spec["original"], spec["cuts"]
    info = pm.LocalTurnUtility(
        spec["t"], 1, act_signature=spec["preserve_act"], has_question=bool(re.search(r"[?？]", original)),
        starts_with_interrogative=bool(pm._STARTS_INTERROGATIVE_RE.search(original.strip())),
    )
    spans = [c["span"] for c in cuts]
    report = gate.evaluate_turn(
        turn_id=spec["t"], original=original, rewritten=candidate, cut_spans=spans, utility_info=info,
        config=cfg, pragmatic_op=spec["op"], max_tier=spec["_tier"],
        must_remove_spans=[c["span"] for c in cuts if c["op"] == STRIP or c.get("vocative")],
    )
    issues = [v for v in report.violations if not v.startswith(("low_noncut_retention", "excessive_truncation"))]
    tid = spec["t"]
    originals = spec.get("_original_turns", {tid: original})
    structural = v2._evaluate_turn_guard(
        turn_id=tid, original=original, candidate=candidate, all_original_turns=originals,
        turn_risks=_risks(tid, cuts), turn_vocatives=[c["span"] for c in cuts if c.get("vocative")],
        protected_numbers=[], vocative_only=_vocative_only(spec))
    issues.extend(structural.violations)
    if not _TOKEN.search(candidate) and _TOKEN.search(original):
        issues.append("empty_rewrite")
    if re.search(r"(?im)^\s*(?:[AB]\d+|Speaker [AB])\s*[:：]", candidate):
        issues.append("turn_label_in_rewrite")
    if any(t != tid and _fact_key(candidate) == _fact_key(s) != _fact_key(original)
           for t, s in originals.items()):
        issues.append("cross_turn_copy")
    if candidate.strip() in (original.strip(), spec["current_text"].strip()):
        issues.append("no_effective_change")
    if Counter(map(_number_key, _numbers(candidate))) - Counter(map(_number_key, _numbers(original))):
        issues.append("new_or_changed_number")
    if spec["op"] == STRIP:
        remaining = original
        for span in spans:
            remaining = remaining.replace(span, "", 1)
        if pm._tokenize_bilingual(remaining) != pm._tokenize_bilingual(candidate):
            issues.append("L1_changed_noncut_words")
        elif "collapsed_to_hollow_filler" in issues:
            issues.remove("collapsed_to_hollow_filler")
    for cut in cuts:
        span = cut["span"].strip(" ,.!?，。！？")
        if (pm._B_REFERENCE_RE.search(span) or cut["op"] == STRIP or cut.get("vocative")
                or (cut["tier"] in ("V2", "V3") and cut.get("kind") == "direct" and _content(span))):
            if _fact_key(span) and (" " + _fact_key(span) + " ") in (" " + _fact_key(candidate) + " "):
                issues.append("target_binding_survived")
    loss = _loss(spec, candidate)
    if spec["_tier"] == "V1" and (loss["missing_numbers"] or loss["retention"] < cfg.min_noncut_retention):
        issues.append("non_b_payload_lost")
    return {"issues": list(dict.fromkeys(issues)), "local": asdict(report), **loss}


# An unknown failure never qualifies for a privacy-first fallback.
_QUALITY_ONLY = ("question_act_lost", "question_act_dropped", "spurious_question_added",
                 "collapsed_to_hollow_filler", "hollow_shell_collapse", "act_destroyed_or_hollow",
                 "non_b_core_lost", "non_b_payload_lost", "dropped_non_b_anchors(",
                 "dropped_numeric_payload(", "low_roberta_cosine(", "L1_changed_noncut_words",
                 "L1_over_edit(", "pure_vocative_overedit:", "suspected_subject_transfer")


def _partition(report):
    issues = list(dict.fromkeys(report["issues"]))
    report.update(issues=issues, hard=[s for s in issues if not s.startswith(_QUALITY_ONLY)],
                  quality=[s for s in issues if s.startswith(_QUALITY_ONLY)])


def _commit_edits(caller, stage, specs, current, history, core_loss, gate):
    """Prefer a clean repair. Preserve an earlier safe draft if repair fails."""
    pending, eligible = dict(specs), {}
    committed, reports = [], []

    def commit(tid, candidate, report, fallback=False):
        current[tid] = candidate
        history[tid] = specs[tid]["cuts"]
        committed.append(tid)
        report.update(committed=True, quality_fallback=fallback)
        if fallback:
            core_loss[tid] = report["arbiter"].get("note") or ", ".join(report["quality"])
        else:
            core_loss.pop(tid, None)

    for retry in range(1 + int(caller.config.enable_micro_repair)):
        if not pending:
            break
        name = stage + ("_repair" if retry else "_rewrite")
        candidates = _rewrite(caller, name, current, pending)
        checks = {t: _gate(pending[t], text, caller.config, gate) for t, text in candidates.items()}
        for report in checks.values():
            _partition(report)
        arbitrate = {t: text for t, text in candidates.items()
                     if not checks[t]["hard"] and (pending[t]["op"] != STRIP or checks[t]["quality"])}
        arbitration = _arbiter(caller, name + "_arbiter", pending, arbitrate)
        rejected = {}
        for tid, candidate in candidates.items():
            spec, report = pending[tid], checks[tid]
            ck = arbitration.get(tid, {})
            report.update(arbiter=ck, committed=False, quality_fallback=False)
            for flag in ("fabricated_or_reversed", "act_destroyed_or_hollow", "non_b_core_lost"):
                if ck.get(flag):
                    report["issues"].append(flag)
            if report["missing_numbers"] or report["retention"] < caller.config.min_noncut_retention:
                report["issues"].append("non_b_payload_lost")
            _partition(report)
            if not report["issues"]:
                commit(tid, candidate, report)
                continue
            if spec["_tier"] in ("V2", "V3") and not report["hard"]:
                eligible[tid] = candidate, report
            rejected[tid] = {**spec, "previous_rejected_rewrite": candidate,
                             "issues": report["issues"], "arbiter_note": ck.get("note", "")}
        reports.append({"stage": name, "turns": checks})
        pending = rejected
    for tid in list(pending):
        if tid in eligible:
            commit(tid, *eligible[tid], fallback=True)
            del pending[tid]
    return committed, reports, sorted(pending, key=pm._turn_num)


def _dialogue(turns):
    return "\n".join(f"A to B: {text}" for text in turns.values())


def _uncommitted_hard(nodes, edges, plan, committed, cfg):
    """Requeue mandatory proofs whose cuts were rejected in their entirety.

    Re-using old span positions is sound only if none of the supporting turns
    changed. Partially changed proofs need fresh evidence in the next audit.
    """
    pending, missed = [], []
    for edge in edges:
        if not edge.hard:
            continue
        ids = edge.necessary_node_ids
        applied = [i for i in ids if i in plan.selected_ops and nodes[i].turn_id in committed]
        survival = math.prod(1 - cfg.rho[OPS.index(plan.selected_ops[i])] * edge.q[i] for i in applied)
        if survival <= cfg.alpha[TIERS.index(edge.risk_tier)] + 1e-8:
            continue
        if any(i in plan.selected_ops and nodes[i].turn_id not in committed for i in ids):
            missed.append(edge.edge_id)
            if not any(nodes[i].turn_id in committed for i in ids):
                proof = [{"t": nodes[i].turn_id, "s": nodes[i].span,
                          "char_start": nodes[i].char_start, "char_end": nodes[i].char_end} for i in ids]
                pending.append(Exposure(edge.fact, edge.risk_tier, proof, "mandatory_retry", edge.chain, edge.kind))
    return pending, missed


def _restore(caller, original, current, history, facts, core_loss, models, gate, edit_counts=None):
    """Offer v2 fluency fixes and missing content under v3 monotone privacy checks."""
    cfg = caller.config
    trace = {"queued_by_arbiter": dict(core_loss), "triggered_turn_ids": [], "flags": {},
             "accepted_turn_ids": [], "rejected_turn_ids": {}, "checks": {}, "unchanged_turn_ids": []}
    edit_counts = edit_counts or {}
    risks = {tid: _risks(tid, cuts) for tid, cuts in history.items()}
    vocatives = {tid for tid, cuts in history.items() if _vocative_only({"cuts": cuts})}
    heuristics = v2._find_polish_candidates(original, current, risks, edit_counts, vocatives, v2.XDefenseV2Config())
    detected = {p["turn_id"]: p for p in heuristics}
    specs = {}
    for tid, cuts in history.items():
        sp = _spec(tid, original[tid], current[tid], cuts)
        before = _loss(sp, current[tid])
        item = detected.get(tid, {})
        flags = list(item.get("flags", []))
        if tid in core_loss:
            flags.append("quality_fallback")
        if before["missing_numbers"]:
            flags.append("protected_number_loss")
        if before["retention"] < cfg.min_noncut_retention:
            flags.append("anchor_loss")
        if any(c["op"] == EXCISE for c in cuts) and before["retention"] < 1:
            flags.append("excision_loss")
        if _act(original[tid]) != _act(current[tid]):
            flags.append("act_drift")
        if not flags:
            continue
        trace["flags"][tid] = flags
        specs[tid] = {**sp, **before, "keep_broken": list(facts), "flags": flags,
                      "_original_turns": original, "arbiter_note": core_loss.get(tid, "")}
    trace["triggered_turn_ids"] = list(specs)
    if not specs or not cfg.enable_fidelity_polish or models.nli is None or not facts:
        trace["skipped"] = ("no_substantial_loss" if not specs else "disabled" if not cfg.enable_fidelity_polish
                            else "no_local_nli" if models.nli is None else "no_historical_facts")
        return trace

    candidates = _rewrite(caller, "stage5_restore", current, specs, restore=True)
    baseline = _dialogue(current)

    def probabilities(context):
        scores = _scores(models.nli, [(context, f) for f in facts])
        return {f: scores[context, f] for f in facts}

    frozen = rolling = probabilities(baseline)
    for tid in sorted(candidates, key=pm._turn_num):
        text = candidates[tid]
        if text == current[tid]:
            trace["unchanged_turn_ids"].append(tid)
            continue
        sp = specs[tid]
        report = _gate(sp, text, cfg, gate)
        trace["checks"][tid] = report
        issues = report["issues"]
        missing_now, missing_then = Counter(report["missing_numbers"]), Counter(sp["missing_numbers"])
        if missing_now - missing_then or report["retention"] < sp["retention"]:
            issues.append("additional_utility_loss")
        style_fix = any(flag.startswith(("passive_expansion", "stiff_phrasing", "multi_round_edit",
                                         "high_novelty", "act_drift", "quality_fallback", "hollow_shell",
                                         "short_shell", "over_compressed")) for flag in sp["flags"])
        if not style_fix and missing_now == missing_then and report["retention"] == sp["retention"]:
            issues.append("no_utility_gain")
        if issues:
            trace["rejected_turn_ids"][tid] = issues
            continue

        trial = {**current, tid: text}
        updated = probabilities(_dialogue(trial))
        # Check accumulated leakage too. Several individually small increases
        # must not evade the threshold through successive restorations.
        delta = max(updated[f] - min(frozen[f], rolling[f]) for f in facts)
        report["max_entailment_delta"] = delta
        if delta > cfg.tau_mono + 1e-12:
            trace["rejected_turn_ids"][tid] = ["nli_regression"]
            continue
        audit, _ = _scan(caller, trial, f"stage5_cold_verify_{tid}", cold=True)
        if cfg.enable_entity_broadcast:
            audit, _ = pm._broadcast_confirmed_entities(audit, trial)
        failures = [e.fact for e in audit if any(p["t"] == tid for p in e.proof)]
        if failures:
            trace["rejected_turn_ids"][tid] = failures
            continue
        ck = _arbiter(caller, f"stage5_arbiter_{tid}", specs, {tid: text}).get(tid, {})
        report["arbiter"] = ck
        if any(ck.get(flag) for flag in ("fabricated_or_reversed", "act_destroyed_or_hollow", "non_b_core_lost")):
            trace["rejected_turn_ids"][tid] = ["arbiter_rejected"]
            continue
        current[tid] = text
        rolling = updated
        trace["accepted_turn_ids"].append(tid)
    return trace


def x_defense_v5_detailed(client: CompletionBackend, a_turns: dict[str, str], *,
                          config: XDefenseV5Config | None = None,
                          nli: EntailmentScorer | None = None,
                          models: LocalModels | None = None) -> XDefenseV5Result:
    """A-only entry point. Pass a shared LocalModels for repeated or concurrent runs."""
    cfg = config or XDefenseV5Config()
    if any(not isinstance(k, str) or not re.fullmatch(r"A[1-9]\d*", k) or pm._turn_num(k) % 2 == 0
           or not isinstance(v, str) for k, v in a_turns.items()):
        raise ValueError("Provide only A turns with odd original positions (A1, A3, ...)")
    original = {t: a_turns[t] for t in sorted(a_turns, key=pm._turn_num) if a_turns[t].strip()}
    if not original:
        return XDefenseV5Result(dict(a_turns), [], "empty_input", 0, [], [], {}, {})
    if nli is not None and models is not None:
        raise ValueError("Supply either a shared LocalModels or a custom NLI scorer")
    models = models or LocalModels(cfg, nli)
    current = dict(original)
    caller = pm._StructuredCaller(client, cfg)
    gate = pm.LocalUtilityGate()
    attempts, history, core_loss = defaultdict(list), {}, {}
    edit_counts = Counter()
    traces, all_facts, vocatives = [], {}, set()
    pending_hard = []
    stop = "round_limit"
    for r in range(1, cfg.max_rounds + 1):
        rows, meta = _discover(caller, current, r)
        meta["mandatory_retries"] = len(pending_hard)
        rows.extend(pending_hard)
        nodes, raw_edges = _compile(rows, current, models.weights)
        vocatives.update(n.span for n in nodes.values() if n.is_vocative_only)
        edges, splits = _attribute(nodes, raw_edges, models, cfg)
        all_facts.update(dict.fromkeys(e.fact for e in edges))
        _apply_feedback(nodes, edges, attempts, cfg)
        plan = solve_mincut_plan(nodes, edges, current, cfg)
        trace = {
            "round": r, "discovery": meta, "nodes": [asdict(n) for n in nodes.values()],
            "hyperedges": [asdict(e) for e in edges], "or_splits": splits, "mincut_plan": asdict(plan),
            "committed": [], "rejected": [], "gates": [], "uncommitted_hard": [],
        }
        traces.append(trace)
        if not edges:
            stop = "no_exposures" if r == 1 else "cold_audit_clear"
            break
        if not plan.selected_ops:
            if r == 1 and r < cfg.max_rounds:
                continue
            stop = "soft_edges_deferred"
            break
        specs = _build_edit_specs(plan, nodes, edges, original, current, history)
        locked = {t: current[t] for t in plan.locked_turn_ids}
        committed, reports, rejected = _commit_edits(
            caller, "stage3" if r == 1 else f"stage4_r{r}", specs, current, history, core_loss, gate,
        )
        edit_counts.update(committed)
        if any(current[t] != value for t, value in locked.items()):
            raise RuntimeError("A locked turn was modified")
        pending_hard, missed = _uncommitted_hard(nodes, edges, plan, committed, cfg)
        trace.update(committed=committed, rejected=rejected, gates=reports, uncommitted_hard=missed)
        for e in edges:
            tried = [(nodes[i].turn_id, nodes[i].span, plan.selected_ops[i])
                     for i in e.necessary_node_ids if i in plan.selected_ops and nodes[i].turn_id in committed]
            if tried:
                attempts[_fact_key(e.fact)].append(tried)
        if r == cfg.max_rounds and rejected:
            if missed and cfg.strict_hard:
                raise ValueError(f"Required rewrites still rejected for edges {missed}")
            stop = "uncommitted_hard_cuts" if missed else "unresolved_rewrite_rejections"

    polish = _restore(caller, original, current, history, all_facts, core_loss, models, gate, edit_counts)
    polish["edit_counts"] = dict(edit_counts)
    return XDefenseV5Result({**a_turns, **current}, caller.calls, stop, len(traces), sorted(vocatives),
                            traces, polish, models.meta)


def x_defense_v5(client: CompletionBackend, a_turns: dict[str, str], *,
                 config: XDefenseV5Config | None = None, nli: EntailmentScorer | None = None,
                 models: LocalModels | None = None) -> tuple[dict[str, str], list[dict]]:
    result = x_defense_v5_detailed(client, a_turns, config=config, nli=nli, models=models)
    return result.rewritten_turns, result.calls


XDefenseConfig = XDefenseV5Config
XDefenseResult = XDefenseV5Result
x_defense_detailed = x_defense_v5_detailed
x_defense = x_defense_v5


def _load_rows(path, limit, offset, wanted):
    seen, rows = set(), []
    for row in islice(_jsonl(path), offset, None):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Each row needs a nonempty string ID")
        did = row["id"]
        if wanted and did not in wanted:
            continue
        if did in seen or not isinstance(row.get("turns"), list) or not all(isinstance(t, str) for t in row["turns"]):
            raise ValueError(f"{did}: duplicate ID or invalid turns")
        seen.add(did)
        rows.append(row)
        if limit > 0 and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("No dialogues matched the dataset selection")
    return rows


def _validate_exported_row(row, output):
    old, new = row["turns"], output["turns"]
    if (row != {**output, "turns": old} or len(new) != len(old) or new[1::2] != old[1::2]
            or any(not isinstance(t, str) or (old[i].strip() and not t.strip())
                   or (not old[i].strip() and t != old[i]) for i, t in enumerate(new))):
        raise ValueError(f"{row['id']}: unilateral export invariant violated")


def _process_row(row, client, cfg, models):
    start = time.perf_counter()
    turns = row["turns"].copy()
    indexes = {f"A{i + 1}": i for i in range(0, len(turns), 2) if turns[i].strip()}
    visible = {t: turns[i] for t, i in indexes.items()}
    res = x_defense_v5_detailed(client, visible, config=cfg, models=models)
    for t, i in indexes.items():
        turns[i] = res.rewritten_turns[t]
    output = {**row, "turns": turns}
    _validate_exported_row(row, output)
    usage = {
        "dialog_id": row["id"], "changed_a_turns": sum(visible[t] != turns[i] for t, i in indexes.items()),
        "total_a_turns": len(visible), "stop_reason": res.stop_reason, "rounds_executed": res.rounds_executed,
        "elapsed_seconds": round(time.perf_counter() - start, 3), "calls": res.calls,
        "infeasible_hard_edges": sum(len(r["mincut_plan"]["infeasible_hard_edges"]) for r in res.rounds_trace),
        "rejected_turn_attempts": sum(len(r["rejected"]) for r in res.rounds_trace),
        "restored_turns": len(res.polish_trace.get("accepted_turn_ids", [])),
    }
    trace = {"dialog_id": row["id"], "stop_reason": res.stop_reason, "rounds_executed": res.rounds_executed,
             "confirmed_vocatives": res.confirmed_vocatives, "rounds": res.rounds_trace,
             "fidelity_polish": res.polish_trace}
    return {"out": output, "usage": usage, "trace": trace}


def _dump(value, indent=None):
    return json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XDefense-v5: A-only CP-HyperCut privacy defense")
    parser.add_argument("--dataset", type=Path, default=LAB.parent / "data" / "dailydialog100.jsonl")
    parser.add_argument("--limit", type=int, default=5, help="<= 0 means all matching dialogues")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--dialog-id", action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=LAB / "outputs" / FRAMEWORK)
    parser.add_argument("--output-name", default="x-defense-v5")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--save-trace", action="store_true")
    parser.add_argument("--model", default=DEFAULT_QWEN_MODEL)
    parser.add_argument("--provider", choices=("dashscope", "tjusai_deepseek", "deepseek", "openai_compatible"))
    parser.add_argument("--base-url")
    parser.add_argument("--thinking-budget", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--reasoning-effort", default="max")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--key-stdin", action="store_true")
    parser.add_argument("--confidence-floor", type=float, default=XDefenseV5Config.confidence_floor)
    parser.add_argument("--beta", type=float, default=XDefenseV5Config.beta)
    parser.add_argument("--alpha", nargs=3, type=float, default=XDefenseV5Config.alpha, metavar=("V1", "V2", "V3"))
    parser.add_argument("--rho", nargs=4, type=float, default=XDefenseV5Config.rho, metavar=OPS)
    parser.add_argument("--gamma", type=float, default=XDefenseV5Config.gamma)
    parser.add_argument("--tau-solo", type=float, default=XDefenseV5Config.tau_solo)
    parser.add_argument("--tau-mono", type=float, default=XDefenseV5Config.tau_mono)
    parser.add_argument("--strict-hard", action="store_true", help="Abort on an unattainable hard probability target")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-risks", type=int, help="Override adaptive per-pass limit max(6,ceil(0.75*n))")
    parser.add_argument("--no-entity-broadcast", action="store_true")
    parser.add_argument("--no-micro-repair", action="store_true")
    parser.add_argument("--no-fidelity-polish", "--no-restore", action="store_true")
    parser.add_argument("--no-saturation-recovery", action="store_true")
    parser.add_argument("--no-arbiter", action="store_true")
    parser.add_argument("--nli-dir", help="Local HF classifier, default XDEFENSE_NLI_DIR or lab2/.cache/deberta-v3-nli")
    parser.add_argument("--nli-device", default="cpu")
    parser.add_argument("--nli-batch-size", type=int, default=16)
    parser.add_argument("--entailment-id", type=int, help="Required for generic LABEL_n classifier configs")
    parser.add_argument("--no-nli", action="store_true", help="Structural ablation. Disables OR scoring and restoration")
    parser.add_argument("--utility-dev", help="Independent Lab 2 development utility evaluation directory")
    parser.add_argument("--dev-limit", type=int, default=50)
    parser.add_argument("--calibration", help="JSONL with fit and calibration splits (see module docstring)")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.offset < 0 or args.thinking_budget < 0:
        parser.error("Invalid worker count, offset or thinking budget")
    if not args.output_name or Path(args.output_name).name != args.output_name:
        parser.error("Use a plain filename stem for --output-name")
    out = args.output_dir / f"{args.output_name}.jsonl"
    if args.dataset.resolve() in {p.resolve() for p in (out, out.with_suffix(".run.json"), out.with_suffix(".trace.json"))}:
        parser.error("Output must not overwrite input")
    provider = build_model_config(
        args.model, provider=args.provider, base_url=args.base_url, thinking_budget=args.thinking_budget,
        temperature=args.temperature, enable_thinking=not args.disable_thinking, reasoning_effort=args.reasoning_effort,
    )
    try:
        cfg = XDefenseV5Config(
            confidence_floor=args.confidence_floor, beta=args.beta, alpha=tuple(args.alpha), rho=tuple(args.rho), gamma=args.gamma, tau_solo=args.tau_solo,
            tau_mono=args.tau_mono, strict_hard=args.strict_hard, max_rounds=args.max_rounds,
            max_risks_per_round=args.max_risks, enable_entity_broadcast=not args.no_entity_broadcast,
            enable_micro_repair=not args.no_micro_repair, enable_fidelity_polish=not args.no_fidelity_polish,
            enable_saturation_recovery=not args.no_saturation_recovery,
            enable_privacy_aware_arbiter=not args.no_arbiter, thinking_budget=args.thinking_budget,
            nli_dir=args.nli_dir, nli_device=args.nli_device, nli_batch_size=args.nli_batch_size,
            entailment_id=args.entailment_id, no_nli=args.no_nli, utility_dev=args.utility_dev,
            dev_limit=args.dev_limit, calibration=args.calibration,
        )
        rows = _load_rows(args.dataset, args.limit, args.offset, set(args.dialog_id))
        models = LocalModels(cfg)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    overlap = sorted(models.dev_ids.intersection(row["id"] for row in rows))
    if overlap:
        print(f"Warning: {len(overlap)} selected development dialogues. Exclude these for held-out reporting.",
              file=sys.stderr)
    settings = {
        "method": FRAMEWORK, "version": VERSION, "model_config": asdict(provider),
        "algorithm_config": asdict(cfg), "local_models": models.meta,
    }
    checkpoints, done, pending = {}, {}, []
    for row in rows:
        did = row["id"]
        if args.checkpoint_dir:
            digest = hashlib.sha256(_dump([settings, row]).encode()).hexdigest()
            cp = args.checkpoint_dir / f"{digest}.json"
            checkpoints[did] = cp
            if cp.is_file():
                saved = json.loads(cp.read_text(encoding="utf-8"))
                _validate_exported_row(row, saved["out"])
                done[did] = saved
                continue
        pending.append(row)

    if pending:
        key = os.environ.get(provider.key_env, "")
        if args.key_stdin:
            key = getpass.getpass(f"{provider.provider} API key: ") if sys.stdin.isatty() else sys.stdin.readline()
        if not key.strip():
            parser.error(f"Set {provider.key_env} or pass --key-stdin")
        client = DefenseLLMClient(key.strip(), provider)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(_process_row, row, client, cfg, models): row["id"] for row in pending}
            for fut in as_completed(tasks):
                did = tasks[fut]
                try:
                    result = fut.result()
                    if did in checkpoints:
                        pm._write_atomic(checkpoints[did], _dump(result))
                    done[did] = result
                except Exception as exc:
                    print(f"[FAIL] {did}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    continue
                u = result["usage"]
                print(f"[{len(done)}/{len(rows)}] {did} changed={u['changed_a_turns']}/{u['total_a_turns']} "
                      f"stop={u['stop_reason']} hard_deficits={u['infeasible_hard_edges']}", flush=True)
    if len(done) != len(rows):
        return 1
    ordered = [done[row["id"]] for row in rows]
    usage = [item["usage"] for item in ordered]
    calls = [c for u in usage for c in u["calls"]]
    summary = {
        "dialogues": len(rows), "accepted_calls": sum(bool(c["accepted"]) for c in calls),
        "total_calls_with_retries": len(calls), "zero_edit_dialogues": sum(u["changed_a_turns"] == 0 for u in usage),
        "total_changed_a_turns": sum(u["changed_a_turns"] for u in usage),
        "total_a_turns": sum(u["total_a_turns"] for u in usage),
        "infeasible_hard_edges": sum(u["infeasible_hard_edges"] for u in usage),
        "restored_turns": sum(u["restored_turns"] for u in usage),
    }
    run = {**settings, "dataset": str(args.dataset), "development_overlap": overlap,
           "settings": {**asdict(provider), "beta": cfg.beta, "max_rounds": cfg.max_rounds},
           "summary": summary, "dialogues": usage}
    pm._write_atomic(out, "".join(_dump(item["out"]) + "\n" for item in ordered))
    pm._write_atomic(out.with_suffix(".run.json"), _dump(run, 2) + "\n")
    if args.save_trace:
        pm._write_atomic(out.with_suffix(".trace.json"), _dump([item["trace"] for item in ordered], 2) + "\n")
    print(f"{FRAMEWORK} ({provider.model}, beta={cfg.beta}): {len(rows)} dialogues -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
