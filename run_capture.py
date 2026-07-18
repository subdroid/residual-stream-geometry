"""Experiment 1 – Activation capture during multilingual generation.

Run a set of causal LMs on translation (Europarl) and coding (LiveCodeBench)
tasks, recording per-layer hidden states (and optionally attention / FFN
sub-component activations) at every generation step.  Results are saved as
compressed .npz files; a JSON run-history enables resumable execution.

Copyright (C) 2026  Sunit Bhattacharya, ProRata AI
"""

import argparse
import hashlib
import json
import os
import torch
from tqdm import tqdm

from capture.hooks import (
    ActivationCapture,
    AsyncWriter,
    save_input_activations,
    save_generation_activations,
    load_activations,
)
from capture.model import empty_device_cache, load_model
from capture.inference import tokenize_prompt

MODELS_LIST = [
    "google/gemma-2-2b-it",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "stabilityai/stablelm-2-1_6b-chat",
    "Qwen/Qwen3-8B"
]

LANG_NAMES = {
    "en": "English",
    "fr": "French",
    "cs": "Czech",
    "de": "German",
    "sv": "Swedish",
}



def collect_activations(
    model, tokenizer, prompt, max_new_tokens=128,
    capture_attn_proj=False, capture_ffn_down=False,
):
    input_ids, attention_mask = tokenize_prompt(model, tokenizer, prompt)
    prompt_len = input_ids.shape[1]

    with ActivationCapture(
        model,
        capture_attn_proj=capture_attn_proj,
        capture_ffn_down=capture_ffn_down,
    ) as cap:
        output = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    generated_ids = output[0, prompt_len:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # step_*[0]  = prompt prefill  (each tensor is [1, prompt_len, hidden])
    # step_*[1:] = generation steps (each tensor is [1, 1, hidden])
    result = {
        "input_ids": input_ids,
        "generated_ids": generated_ids,
        "generated_text": generated_text,
        "input_activations": cap.step_hidden_states[0],
        "all_activations": cap.step_hidden_states,
    }
    if capture_attn_proj:
        result["input_attn_proj"] = cap.step_attn_proj[0]
        result["all_attn_proj"] = cap.step_attn_proj
    if capture_ffn_down:
        result["input_ffn_down"] = cap.step_ffn_down[0]
        result["all_ffn_down"] = cap.step_ffn_down
    return result


def save_all_activations(result, path_prefix, writer,
                         capture_attn_proj=False, capture_ffn_down=False):
    """Save hidden-state (and optionally attn/ffn) activations for one sample."""
    save_input_activations(
        result["input_activations"],
        f"{path_prefix}_input_activations.npz",
        writer=writer,
    )
    save_generation_activations(
        result["all_activations"],
        f"{path_prefix}_step_activations.npz",
        writer=writer,
    )

    for flag, key_prefix in [
        (capture_attn_proj, "attn_proj"),
        (capture_ffn_down, "ffn_down"),
    ]:
        if flag:
            save_input_activations(
                result[f"input_{key_prefix}"],
                f"{path_prefix}_input_{key_prefix}.npz",
                writer=writer,
            )
            save_generation_activations(
                result[f"all_{key_prefix}"],
                f"{path_prefix}_step_{key_prefix}.npz",
                writer=writer,
            )


def translation_prompt(pair_key, sentence):
    src, tgt = pair_key.split("_")
    return (
        f"Translate the following {LANG_NAMES[src]} sentence into {LANG_NAMES[tgt]}.\n"
        f"Output ONLY the translated sentence. No preamble, commentary, or labels.\n\n"
        f"{sentence}"
    )


def load_translation_data():
    with open("data/processed_data_europarl.json") as f:
        return json.load(f)


def load_coding_data():
    with open("data/processed_coding_data.json") as f:
        return json.load(f)


def coding_prompt_format(item):
    prompt = (
        "Solve the following programming problem. "
        "Write a complete solution in Python.\n\n"
        f"## {item['question_title']}\n\n"
        f"{item['question_content']}\n"
    )
    if item.get("starter_code"):
        prompt += f"\n### Starter Code\n```python\n{item['starter_code']}\n```\n"
    prompt += "\n### Solution\n```python\n"
    return prompt


def flush_run_hist(run_hist, path):
    with open(path, "w") as f:
        json.dump(run_hist, f, indent=4)


def run_translation_task(model, tokenizer, model_name, data, run_hist,
                         output_fol, run_hist_path, writer,
                         capture_attn_proj=False, capture_ffn_down=False,
                         max_samples=None):

    model_hist = run_hist.setdefault("translation", {}).setdefault(model_name, {})
    model_fol = os.path.join(output_fol, "translation", model_name)

    for lang_pair, lang_pair_data in data.items():
        print(f"Processing {lang_pair}...with {model_name}")
        langs = list(lang_pair_data.keys())
        directions = {langs[0]: f"{langs[0]}_{langs[1]}",
                      langs[1]: f"{langs[1]}_{langs[0]}"}

        for src_lang, direction in directions.items():
            direction_fol = os.path.join(model_fol, lang_pair, src_lang)
            os.makedirs(direction_fol, exist_ok=True)
            direction_hist = model_hist.setdefault(direction, {})
            n_total = 0

            for sent in tqdm(lang_pair_data[src_lang][:100]):
                if max_samples >= 0 and n_total >= max_samples:
                    break

                prompt = translation_prompt(direction, sent)
                hash_ = hashlib.sha256(prompt.encode()).hexdigest()
                if hash_ in direction_hist:
                    n_total += 1
                    continue

                result = collect_activations(
                    model, tokenizer, prompt,
                    capture_attn_proj=capture_attn_proj,
                    capture_ffn_down=capture_ffn_down,
                )
                direction_hist[hash_] = {
                    "source_text": sent,
                    "generated_text": result["generated_text"],
                }
                save_all_activations(
                    result, os.path.join(direction_fol, hash_), writer,
                    capture_attn_proj=capture_attn_proj,
                    capture_ffn_down=capture_ffn_down,
                )
                flush_run_hist(run_hist, run_hist_path)
                n_total += 1
    return run_hist


def run_coding_task(model, tokenizer, model_name, data, run_hist,
                    output_fol, run_hist_path, writer,
                    capture_attn_proj=False, capture_ffn_down=False,
                    max_samples=None):

    model_hist = run_hist.setdefault("coding", {}).setdefault(model_name, {})
    base_model_fol = os.path.join(output_fol, "coding", model_name)
    n_total = 0

    for item in tqdm(data):
        if max_samples >= 0 and n_total >= max_samples:
            break

        hash_ = hashlib.sha256(item["question_id"].encode()).hexdigest()
        if hash_ in model_hist:
            n_total += 1
            continue

        difficulty = item["difficulty"]
        diff_fol = os.path.join(base_model_fol, difficulty)
        os.makedirs(diff_fol, exist_ok=True)

        prompt = coding_prompt_format(item)
        result = collect_activations(
            model, tokenizer, prompt,
            max_new_tokens=128,
            capture_attn_proj=capture_attn_proj,
            capture_ffn_down=capture_ffn_down,
        )
        model_hist[hash_] = {
            "question_id": item["question_id"],
            "difficulty": difficulty,
            "generated_text": result["generated_text"],
        }
        save_all_activations(
            result, os.path.join(diff_fol, hash_), writer,
            capture_attn_proj=capture_attn_proj,
            capture_ffn_down=capture_ffn_down,
        )
        flush_run_hist(run_hist, run_hist_path)
        n_total += 1

    return run_hist


MAX_SAMPLES = {
    "Qwen/Qwen3-0.6B": 150,
    "Qwen/Qwen3-1.7B": 150,
    "Qwen/Qwen3-4B": 150,
    "Qwen/Qwen3-8B": 150,
    "google/gemma-2-2b-it": 150,
    "stabilityai/stablelm-2-1_6b-chat": 150,
}


def _coding_complete(run_hist, model_name, max_samples):
    """Return True if the coding task already has >= max_samples entries."""
    return len(run_hist.get("coding", {}).get(model_name, {})) >= max_samples


def _translation_complete(run_hist, model_name, data, max_samples):
    """Return True if every translation direction already has >= max_samples entries."""
    model_hist = run_hist.get("translation", {}).get(model_name, {})
    if not model_hist:
        return False
    for lang_pair, lang_pair_data in data.items():
        langs = list(lang_pair_data.keys())
        for src in langs:
            tgt = langs[1] if src == langs[0] else langs[0]
            direction = f"{src}_{tgt}"
            if len(model_hist.get(direction, {})) < max_samples:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Capture model activations.")
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run capture even for tasks/models that are already complete.",
    )
    args = parser.parse_args()

    run_hist_path = "run_hist.json"
    output_fol = "output"

    if os.path.exists(run_hist_path):
        with open(run_hist_path) as f:
            run_hist = json.load(f)
    else:
        run_hist = {}

    os.makedirs(output_fol, exist_ok=True)

    coding_data = load_coding_data()
    translation_data = load_translation_data()

    with AsyncWriter(max_workers=4) as writer:
        for model_name in MODELS_LIST:
            max_samples = MAX_SAMPLES.get(model_name, 20)

            coding_done = (not args.force
                           and _coding_complete(run_hist, model_name, max_samples))
            translation_done = (not args.force
                                and _translation_complete(run_hist, model_name,
                                                          translation_data, max_samples))

            if coding_done and translation_done:
                print(f"\n  {model_name}: all tasks complete, skipping.")
                continue

            print(f"\n{'='*60}")
            print(f"  Loading model: {model_name}")
            print(f"{'='*60}")
            model, tokenizer = load_model(model_id=model_name, cache_dir="hf_cache")

            if coding_done:
                print(f"  Coding task already complete for {model_name}, skipping.")
            else:
                print(f"Running coding task for {model_name} ({max_samples} samples)...")
                run_hist = run_coding_task(
                    model, tokenizer, model_name,
                    coding_data, run_hist, output_fol, run_hist_path, writer,
                    max_samples=max_samples,
                )

            if translation_done:
                print(f"  Translation task already complete for {model_name}, skipping.")
            else:
                print(f"Running translation task for {model_name} ({max_samples} samples)...")
                run_hist = run_translation_task(
                    model, tokenizer, model_name,
                    translation_data, run_hist, output_fol, run_hist_path, writer,
                    max_samples=max_samples,
                )

            writer.flush()
            del model, tokenizer
            empty_device_cache()


if __name__ == "__main__":
    main()
