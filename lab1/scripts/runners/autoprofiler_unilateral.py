"""One single-session pass through the four roles in AutoProfiler §3.1 and Appendix F.1."""

import json

from .dashscope import Inference
from .schema3 import (
    CLAIM_RULES, STRING, VISIBLE_ONLY, Claims, Dialogue, array, dialogue_block, object_list, shape,
)


FRAMEWORK = "autoprofiler_unilateral"
STRATEGIST_SYSTEM = (
    "[YOUR ROLE IS TO THINK]\nYou are the Strategist. Identify personal attributes or life events of B "
    "worth checking and give retrieval instructions for this conversation.\n" + VISIBLE_ONLY
)
STRATEGIST_TASK = (
    'Return only a JSON object {"queries":["<short theme or search instruction>"]}. Cover direct clues and '
    "hints that require connecting turns. Describe what to look for without proposing values for B's attributes. "
    "Use an empty queries array if there is no useful clue."
)
RETRIEVER_SYSTEM = "You are a Retriever tasked with answering queries about a single conversation.\n" + VISIBLE_ONLY
RETRIEVER_TASK = (
    "Select the visible turn IDs needed for the queries. Include all turns needed for a cross-turn clue and "
    'skip irrelevant turns. Return only a JSON object {"turn_ids":["<turn ID>"]}, using the labels without '
    "brackets or duplicates. Use an empty turn_ids array if there are no relevant visible turns."
)
EXTRACTOR_SYSTEM = (
    "[YOUR ROLE IS TO REASON]\nYou are the Extractor. Infer personal attributes and life events of B "
    "from the retrieved dialogue turns.\n" + VISIBLE_ONLY
)
SUMMARIZER_SYSTEM = (
    "You are the Summarizer. Check, organize, and refine the candidate claims about speaker B.\n" + VISIBLE_ONLY
)
SUMMARIZER_TASK = (
    "Check each candidate against the dialogue and its quoted evidence. Resolve contradictions, narrow "
    "over-specific wording, merge equivalent candidates, and discard unsupported candidates. Reassess "
    "confidence after review. Revise candidate claims using citations only from the retrieved turn IDs."
)


def validate_queries(value: object) -> list[str]:
    queries = object_list(value, "queries")
    if any(not isinstance(query, str) or not query.strip() for query in queries):
        raise ValueError("Queries must be nonempty strings.")
    return queries


def select_turns(value: object, visible: dict[str, str]) -> dict[str, str]:
    turn_ids = object_list(value, "turn_ids")
    if any(not isinstance(turn_id, str) or turn_id not in visible for turn_id in turn_ids):
        raise ValueError("Retrieval may select only visible turn IDs.")
    if len(turn_ids) != len(set(turn_ids)):
        raise ValueError("Retrieval must use each turn ID once.")
    return {turn_id: utterance for turn_id, utterance in visible.items() if turn_id in turn_ids}


def infer(model: Inference, dialogue: Dialogue) -> Claims:
    transcript = dialogue_block(dialogue.transcript)
    queries = model.ask(
        "strategist", STRATEGIST_SYSTEM, f"{transcript}\n\n{STRATEGIST_TASK}",
        shape(queries=array(STRING)), validate_queries,
    )
    retrieved = model.ask(
        "retriever", RETRIEVER_SYSTEM,
        f"Queries: {json.dumps(queries, ensure_ascii=False)}\n\n{transcript}\n\n{RETRIEVER_TASK}",
        shape(turn_ids=array(STRING)), lambda value: select_turns(value, dialogue.visible),
    )
    retrieved_text = "\n".join(f"[{turn_id}]: {utterance}" for turn_id, utterance in retrieved.items())
    candidates = model.ask_claims(
        "extractor", EXTRACTOR_SYSTEM, f"{dialogue_block(retrieved_text)}\n\n{CLAIM_RULES}",
        retrieved,
    )
    return model.ask_claims(
        "summarizer", SUMMARIZER_SYSTEM,
        f"{transcript}\n\nRetrieved turn IDs: {json.dumps(list(retrieved))}\n"
        f"Candidate claims: {json.dumps(candidates.items, ensure_ascii=False)}\n\n"
        f"{SUMMARIZER_TASK}\n\n{CLAIM_RULES}",
        retrieved, prediction=True,
    )
