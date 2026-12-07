"""LoRA fine-tuning. Runs on a GPU (free Kaggle/Colab T4 is enough for ~1.5B models).

    python -m app.finetune.train_lora --data data/run1/train.jsonl --out models/run1-adapter

Use --dry-run to validate the data and config on any machine (no GPU, no model download).

LoRA in one paragraph: instead of updating all of the model's billions of weights, we freeze
them and learn small low-rank "patch" matrices (A x B) next to selected layers. That is
~0.5-1% of the parameters, so it trains in minutes on a small GPU and the result is a tiny
adapter file (tens of MB) instead of a whole new model."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from app.finetune.dataset import read_jsonl

IGNORE = -100  # label value the loss function skips


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_r: int = 16  # rank of the patch matrices: higher = more capacity, more memory
    lora_alpha: int = 32  # scaling of the patch; alpha/r is the effective strength
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4
    max_len: int = 512


def mask_prompt_labels(prompt_ids: list[int], answer_ids: list[int]) -> dict[str, list[int]]:
    """Build one training example where only the answer tokens count toward the loss."""
    input_ids = prompt_ids + answer_ids
    labels = [IGNORE] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def encode_record(tokenizer, record: dict, max_len: int) -> dict[str, list[int]]:
    msgs = record["messages"]
    prompt_ids = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True)
    answer_ids = tokenizer(msgs[-1]["content"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ex = mask_prompt_labels(list(prompt_ids), list(answer_ids))
    return {k: v[:max_len] for k, v in ex.items()}


def train(data_path: Path, out_dir: Path, cfg: TrainConfig) -> None:
    # Heavy imports live here so the rest of the project (and the tests) never need a GPU stack.
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # float32 base weights + fp16 autocast: avoids the "unscale FP16 gradients" error on T4 GPUs
    # (T4 has no bfloat16). 1.5B params = ~6 GB, which fits in 16 GB.
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable()  # trade compute for memory
    model.enable_input_require_grads()  # needed so checkpointing works with frozen base weights
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules, task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    dataset = [encode_record(tokenizer, r, cfg.max_len) for r in read_jsonl(data_path)]
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=cfg.epochs, learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        fp16=torch.cuda.is_available(), logging_steps=5, save_strategy="no", report_to=[],
        lr_scheduler_type="cosine", warmup_ratio=0.05,
    )
    Trainer(
        model=model, args=args, train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE),
    ).train()
    model.save_pretrained(out_dir)  # saves only the small adapter
    tokenizer.save_pretrained(out_dir)
    print(f"adapter saved to {out_dir}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-model", default=TrainConfig.base_model)
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = TrainConfig(base_model=args.base_model, epochs=args.epochs)
    records = read_jsonl(args.data)
    if not records:
        raise SystemExit("train.jsonl is empty: generate more questions (--per-passage) or add documents.")
    if args.dry_run:
        print(f"OK: {len(records)} examples, base={cfg.base_model}, lora r={cfg.lora_r}, epochs={cfg.epochs}")
        return
    train(args.data, args.out, cfg)


if __name__ == "__main__":
    main()
