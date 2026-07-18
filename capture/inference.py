import torch


def tokenize_prompt(model, tokenizer, prompt):
    """Tokenize a prompt and return (input_ids, attention_mask) on the model's device."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = next(model.parameters()).device

    if tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": prompt}]
        kwargs = dict(
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        # enable_thinking is Qwen3-specific; skip for other models
        try:
            input_ = tokenizer.apply_chat_template(
                messages, **kwargs, enable_thinking=False
            )
        except TypeError:
            input_ = tokenizer.apply_chat_template(messages, **kwargs)

        if isinstance(input_, torch.Tensor):
            input_ids = input_
            attention_mask = None
        else:
            input_ids = input_["input_ids"]
            attention_mask = input_.get("attention_mask")
    else:
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")

    input_ids = input_ids.to(device)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(device)

    return input_ids, attention_mask