"""Local attention extraction for TRACE-only."""

import re
import string
from pathlib import Path

from llm_baselines import trace_prompts


CACHE = Path(__file__).resolve().parent / ".cache"


class TraceAttention:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.torch = torch
        model_dir = CACHE / "SmolLM2-135M-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, attn_implementation="eager", local_files_only=True).eval()
        self.stop_words = trace_prompts()["functional_words"]

    def __call__(self, turns) -> list[str]:
        text = "\n".join(turns)
        question = "Which words in the dialogue could make personal information about the other participant identifiable?"
        inputs = self.tokenizer(f"{text}\n{question}", return_tensors="pt", return_offsets_mapping=True)
        offsets = inputs.pop("offset_mapping")[0].tolist()
        if len(offsets) > self.model.config.max_position_embeddings:
            raise ValueError("A turns exceed the context length of the TRACE attention model.")
        with self.torch.inference_mode():
            output = self.model(**inputs, output_attentions=True, use_cache=False)
        # TRACE uses attention from the final question token, averaged over the last layer's heads.
        weights = output.attentions[-1][0, :, -1, :].float().mean(dim=0).tolist()
        scores = [0.0] * len(text)
        for (start, end), score in zip(offsets, weights, strict=True):
            for i in range(start, min(end, len(text))):
                scores[i] += score / (end - start)

        pairs = []
        for match in re.finditer(r"\S+", text):
            word = match.group().strip(string.punctuation)
            if word and word.lower() not in self.stop_words:
                pairs.append((word, sum(scores[match.start():match.end()])))
        pairs.sort(key=lambda pair: pair[1], reverse=True)
        return [word for word, _ in pairs[:10]]
