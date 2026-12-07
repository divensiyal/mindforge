"""The fine-tuned candidate setups for the evaluation runner.

  FineTunedSystem(model, tokenizer)                  -> "fine-tuned only"  (knowledge lives in the weights)
  FineTunedSystem(model, tokenizer, retriever=...)   -> "fine-tuned + RAG" (weights + retrieved context)

Both are callables question -> SystemOutput, so the runner scores them like any other setup."""

import time

from app.eval.schemas import SystemOutput
from app.rag.pipeline import BASE_SYSTEM, RAG_SYSTEM
from app.rag.types import Retriever


class FineTunedSystem:
    def __init__(self, model, tokenizer, retriever: Retriever | None = None, k: int = 4, max_new_tokens: int = 64):
        self.model, self.tokenizer = model, tokenizer
        self.retriever, self.k, self.max_new_tokens = retriever, k, max_new_tokens

    @classmethod
    def load(cls, base_model: str, adapter_dir: str, **kwargs) -> "FineTunedSystem":
        """Load the frozen base model and attach the small trained adapter on top."""
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype="auto", device_map="auto")
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        return cls(model, tokenizer, **kwargs)

    def __call__(self, question: str) -> SystemOutput:
        import torch

        start = time.perf_counter()
        contexts: list[str] = []
        if self.retriever is not None:
            contexts = [c.text for c, _ in self.retriever.search(question, self.k)]
            system = RAG_SYSTEM
            user = "Context:\n" + "\n---\n".join(contexts) + f"\n\nQuestion: {question}"
        else:
            system, user = BASE_SYSTEM, question  # must match the prompt used in training

        prompt_ids = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            add_generation_prompt=True, return_tensors="pt",
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(prompt_ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_ids = out[0][prompt_ids.shape[1]:]
        return SystemOutput(
            answer=self.tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            contexts=contexts,
            latency_s=time.perf_counter() - start,
            prompt_tokens=int(prompt_ids.shape[1]),
            completion_tokens=int(len(new_ids)),
        )
