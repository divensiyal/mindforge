"""Small Hugging Face helpers shared by training and inference, so both build
prompts byte-for-byte the same way (a train/inference prompt mismatch silently
wrecks a fine-tuned model)."""

CHATML_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def prepare_tokenizer(tokenizer):
    """Give tokenizers without a chat template or pad token sensible defaults."""
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = CHATML_TEMPLATE
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    return tokenizer


def prompt_text(tokenizer, messages: list[dict]) -> str:
    # tokenize=False then encode separately: apply_chat_template's tokenized return
    # type has changed across transformers versions; plain text never does.
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer(prompt_text(tokenizer, messages), add_special_tokens=False)["input_ids"]


def best_dtype():
    import torch

    if torch.cuda.is_available():
        # T4 (free Colab/Kaggle) has no bfloat16; A100/L4 do.
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
