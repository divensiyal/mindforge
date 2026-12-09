"""LoRA fine-tuning. Runs on a GPU (free Kaggle/Colab T4 is enough for ~1.5B models).

    python -m app.finetune.train_lora --data data/run1/train.jsonl --out models/run1-adapter

--dry-run validates the data and config on any machine (no GPU, no model download).
--max-steps N runs a few steps only (CI smoke test on a tiny model).

LoRA freezes the base model and learns small low-rank matrices next to the attention
and MLP projections (~1% of parameters), so it trains in minutes and saves a tiny adapter."""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.finetune.dataset import read_jsonl
from app.finetune.hf_utils import prepare_tokenizer, prompt_ids

IGNORE = -100  # label value the loss function skips
CONFIG_FILE = "mindforge_train.json"


@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    lora_r: int = 16  # rank of the low-rank matrices: higher = more capacity, more memory
    lora_alpha: int = 32  # alpha / r is the effective strength of the update
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4
    max_len: int = 512
    max_steps: int = -1  # -1 = train for `epochs`
    seed: int = 7


def mask_prompt_labels(prompt: list[int], answer: list[int]) -> dict[str, list[int]]:
    """One training example where only the answer tokens count toward the loss."""
    input_ids = prompt + answer
    labels = [IGNORE] * len(prompt) + answer
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


def encode_record(tokenizer, record: dict, max_len: int) -> dict[str, list[int]]:
    msgs = record["messages"]
    eos = tokenizer.eos_token or ""
    answer = tokenizer(msgs[-1]["content"] + eos, add_special_tokens=False)["input_ids"]
    ex = mask_prompt_labels(prompt_ids(tokenizer, msgs[:-1]), list(answer))
    return {k: v[:max_len] for k, v in ex.items()}


def train(data_path: Path, out_dir: Path, cfg: TrainConfig) -> dict:
    # Heavy imports live here so the API server and tests never need a GPU stack.
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed,
    )

    set_seed(cfg.seed)
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(cfg.base_model))

    # float32 master weights + fp16 autocast: the stable recipe on T4 (no bf16).
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, torch_dtype=torch.float32)
    model.config.use_cache = False  # incompatible with gradient checkpointing
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    targets = [m for m in cfg.target_modules if m in present] or "all-linear"
    model = get_peft_model(
        model,
        LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                   target_modules=targets, task_type="CAUSAL_LM"),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    records = read_jsonl(data_path)
    dataset = [encode_record(tokenizer, r, cfg.max_len) for r in records]
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        learning_rate=cfg.lr, per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum, fp16=torch.cuda.is_available(),
        logging_steps=5, save_strategy="no", report_to=[], lr_scheduler_type="cosine",
        warmup_ratio=0.05, remove_unused_columns=False, seed=cfg.seed,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=IGNORE),
    )
    output = trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)  # only the small adapter
    tokenizer.save_pretrained(out_dir)
    summary = {
        "config": asdict(cfg),
        "target_modules_used": targets,
        "train_examples": len(records),
        "trainable_params": trainable,
        "total_params": total,
        "train_loss": output.training_loss,
        "log_history": trainer.state.log_history,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out_dir / CONFIG_FILE).write_text(json.dumps(summary, indent=2, default=str))
    print(f"adapter saved to {out_dir} (final train loss {output.training_loss:.4f})")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-model", default=TrainConfig.base_model)
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--lora-r", type=int, default=TrainConfig.lora_r)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cfg = TrainConfig(
        base_model=args.base_model, epochs=args.epochs, lr=args.lr, lora_r=args.lora_r,
        lora_alpha=2 * args.lora_r, batch_size=args.batch_size, max_steps=args.max_steps,
    )
    records = read_jsonl(args.data)
    if not records:
        raise SystemExit("train.jsonl is empty: generate more questions (--per-passage) or add documents.")
    if args.dry_run:
        print(f"OK: {len(records)} examples, base={cfg.base_model}, lora r={cfg.lora_r}, epochs={cfg.epochs}")
        return
    train(args.data, args.out, cfg)


if __name__ == "__main__":
    main()
