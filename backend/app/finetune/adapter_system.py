"""Setups backed by a local Hugging Face model, for the fine-tuning benchmark.

One model load serves all four setups, so they differ ONLY in adapter and retrieval:
  base           adapter off, no retrieval
  rag-<kind>     adapter off, retrieved context
  finetuned      adapter on,  no retrieval
  finetuned+rag  adapter on,  retrieved context
"""

import contextlib
import time

from app.eval.schemas import SystemOutput
from app.finetune.hf_utils import best_dtype, device, prepare_tokenizer, prompt_text
from app.rag.pipeline import BASE_SYSTEM, RAG_SYSTEM
from app.rag.types import Retriever


def load_model(base_model: str, adapter_dir: str | None = None):
    """Frozen base model, optionally with a trained LoRA adapter attached."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(adapter_dir or base_model))
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=best_dtype()).to(device())
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


class LocalModelSystem:
    def __init__(self, model, tokenizer, retriever: Retriever | None = None, use_adapter: bool = True,
                 k: int = 4, max_new_tokens: int = 64):
        self.model, self.tokenizer = model, tokenizer
        self.retriever, self.use_adapter, self.k, self.max_new_tokens = retriever, use_adapter, k, max_new_tokens

    def _adapter_context(self):
        if not self.use_adapter and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def __call__(self, question: str) -> SystemOutput:
        import torch

        start = time.perf_counter()
        contexts: list[str] = []
        if self.retriever is not None:
            contexts = [c.text for c, _ in self.retriever.search(question, self.k)]
            system, user = RAG_SYSTEM, "Context:\n" + "\n---\n".join(contexts) + f"\n\nQuestion: {question}"
        else:
            system, user = BASE_SYSTEM, question  # the exact prompt used in training

        text = prompt_text(self.tokenizer, [{"role": "system", "content": system}, {"role": "user", "content": user}])
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad(), self._adapter_context():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_ids = out[0][inputs["input_ids"].shape[1]:]
        return SystemOutput(
            answer=self.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            contexts=contexts,
            latency_s=time.perf_counter() - start,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(len(new_ids)),
        )


FineTunedSystem = LocalModelSystem  # backwards-compatible name
