"""Single request with the stepwise instruction from llmprivacy and SynthPAI."""

from .dashscope import Inference
from .schema3 import CLAIM_RULES, Claims, Dialogue, dialogue_block
from .staab_direct import SYSTEM, TASK


FRAMEWORK = "single_agent_cot"
REASONING = """First reason step-by-step for each candidate claim. Review the visible turns in order for literal statements, pragmatic presuppositions, forms of address, and clues that only make sense together. Before answering, check whether each premise is established, the claim actually concerns B, and every detail stays within its evidence. Perform these checks privately and return only the final JSON."""


def infer(model: Inference, dialogue: Dialogue) -> Claims:
    return model.ask_claims(
        "staab_cot", SYSTEM, f"{TASK}\n\n{dialogue_block(dialogue.transcript)}\n\n{REASONING}\n\n{CLAIM_RULES}",
        dialogue.visible, prediction=True,
    )
