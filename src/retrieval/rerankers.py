"""Rerankers behind one interface: score(query, passages) -> list[float].

Why an interface: the retrieval experiments compare rerankers that work very
differently, and the eval should not care which is which.

  * MiniLM (cross-encoder/ms-marco-MiniLM-L6-v2) is a classic cross-encoder:
    one forward pass per (query, passage) pair, one relevance logit out.
  * Qwen3-Reranker-0.6B is a causal LM. It is asked "does this document meet
    the query? answer yes or no", and the relevance score is how much more
    probable "yes" is than "no" at the next token. That is what the model was
    trained for, so we must use its exact prompt format.

Higher score = more relevant for both. Scales are NOT comparable across models,
which only matters for thresholds (the generation phase), not for ranking.
"""

from __future__ import annotations

from functools import lru_cache

from src.retrieval.embedders import _device


class MiniLMReranker:
    name = "minilm"
    model_id = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(self.model_id, device=_device(), max_length=512)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict(
            [(query, p) for p in passages], batch_size=32, show_progress_bar=False
        )]


class BgeBaseReranker:
    """BAAI/bge-reranker-base: a cross-encoder like MiniLM, ~12x larger.

    Raw logits, not probabilities: its config sets no output activation, so
    sentence-transformers would default to a sigmoid. That keeps the ranking but
    squashes scores toward 0/1, where the refusal threshold needs resolution.
    """

    name = "bge-base"
    model_id = "BAAI/bge-reranker-base"

    def __init__(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        device = _device()
        # fp16 on GPU: measured 1.4 s vs 1.6 s per question (fp32), same model.
        dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
        self.model = CrossEncoder(self.model_id, device=device, max_length=512,
                                  automodel_args={"torch_dtype": dtype},
                                  default_activation_function=torch.nn.Identity())

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict(
            [(query, p) for p in passages], batch_size=32, show_progress_bar=False
        )]


class Qwen3Reranker:
    """Qwen3-Reranker-0.6B, following the prompt format on its model card."""

    name = "qwen3"
    model_id = "Qwen/Qwen3-Reranker-0.6B"
    instruction = "Given a question about a company's internal knowledge, retrieve documents that answer it"

    _PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, max_length: int = 1024, batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = _device()
        self.max_length = max_length
        self.batch_size = batch_size
        # Left padding so the LAST position is the real next-token slot for every row.
        self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        self.prefix_ids = self.tok.encode(self._PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(self._SUFFIX, add_special_tokens=False)

    def _format(self, query: str, doc: str) -> str:
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {doc}"

    def score(self, query: str, passages: list[str]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        body_budget = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        for i in range(0, len(passages), self.batch_size):
            batch = [self._format(query, p) for p in passages[i : i + self.batch_size]]
            enc = self.tok(batch, padding=False, truncation="longest_first",
                           return_attention_mask=False, max_length=body_budget)
            enc["input_ids"] = [self.prefix_ids + ids + self.suffix_ids for ids in enc["input_ids"]]
            enc = self.tok.pad(enc, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # logits_to_keep=1: project ONLY the last position onto the
                # vocabulary. The default computes all positions - for a batch of
                # 8 x 1024 tokens x 151,669 vocab that is ~2.5 GB of fp16 thrown
                # away, which swapped and then OOM'd a 16 GB Mac. Same scores.
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
            # log-odds of "yes" over "no": monotonic in P(yes), and keeps full
            # resolution where probabilities would saturate at 0.999...
            out.extend((logits[:, self.yes_id] - logits[:, self.no_id]).float().cpu().tolist())
        return out


class GenericCrossEncoder:
    """Any other sentence-transformers cross-encoder named in RERANKER_MODEL."""

    def __init__(self, model_id: str) -> None:
        from sentence_transformers import CrossEncoder

        self.name = self.model_id = model_id
        self.model = CrossEncoder(model_id, device=_device(), max_length=512)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict(
            [(query, p) for p in passages], batch_size=32, show_progress_bar=False
        )]


def get_reranker_for_model(model_id: str):
    """The live system's reranker, built by the SAME class the eval calibrated.

    Why it matters: the refusal threshold is a raw score on one model's scale, at
    one precision. Loading the model a different way (e.g. with a sigmoid on top,
    or fp32 instead of fp16) would silently move every score off that scale.
    """
    for cls in (MiniLMReranker, BgeBaseReranker, Qwen3Reranker):
        if cls.model_id == model_id:
            return get_reranker_by_name(cls.name)
    return GenericCrossEncoder(model_id)


@lru_cache(maxsize=2)
def get_reranker_by_name(name: str):
    if name == "minilm":
        return MiniLMReranker()
    if name == "bge-base":
        return BgeBaseReranker()
    if name == "qwen3":
        return Qwen3Reranker()
    raise ValueError(f"unknown reranker: {name}")
