"""Metrics package — shared runner for iterating output folders and saving results."""

import os
import json
from typing import Callable


OUTPUT_DIR = "output"
RESULTS_BASE = "results"


def run_metric(metric_name: str, process_fn: Callable[[str], dict],
               skip_existing: bool = True) -> None:
    """Walk all output folders, call process_fn on each activation dir, save JSON.

    Parameters
    ----------
    metric_name : str
        Used for the results subdirectory and output filename.
    process_fn : callable
        Takes an activation directory path, returns a dict of results.
    skip_existing : bool
        If True (default), skip directories whose result JSON already exists.
    """
    results_dir = os.path.join(RESULTS_BASE, metric_name)

    for task in sorted(os.listdir(OUTPUT_DIR)):
        task_path = os.path.join(OUTPUT_DIR, task)
        if not os.path.isdir(task_path):
            continue

        print(f"\n=== Task: {task} ===")

        for vendor in sorted(os.listdir(task_path)):
            vendor_path = os.path.join(task_path, vendor)
            if not os.path.isdir(vendor_path):
                continue

            for model in sorted(os.listdir(vendor_path)):
                model_path = os.path.join(vendor_path, model)
                if not os.path.isdir(model_path):
                    continue

                if task == "coding":
                    for difficulty in sorted(os.listdir(model_path)):
                        diff_path = os.path.join(model_path, difficulty)
                        if not os.path.isdir(diff_path):
                            continue
                        out_dir = os.path.join(results_dir, task, vendor, model, difficulty)
                        out_path = os.path.join(out_dir, f"{metric_name}.json")
                        if skip_existing and os.path.isfile(out_path):
                            print(f"\n  {vendor}/{model} / {difficulty}  [skip]")
                            continue
                        print(f"\n  {vendor}/{model} / {difficulty}")
                        results = process_fn(diff_path)
                        os.makedirs(out_dir, exist_ok=True)
                        with open(out_path, "w") as f:
                            json.dump(results, f)
                        print(f"  -> {out_path}")

                elif task == "translation":
                    for lang_pair in sorted(os.listdir(model_path)):
                        lp_path = os.path.join(model_path, lang_pair)
                        if not os.path.isdir(lp_path):
                            continue
                        for lang in sorted(os.listdir(lp_path)):
                            lang_path = os.path.join(lp_path, lang)
                            if not os.path.isdir(lang_path):
                                continue
                            out_dir = os.path.join(results_dir, task, vendor, model, lang_pair, lang)
                            out_path = os.path.join(out_dir, f"{metric_name}.json")
                            if skip_existing and os.path.isfile(out_path):
                                print(f"\n  {vendor}/{model} / {lang_pair} / {lang}  [skip]")
                                continue
                            print(f"\n  {vendor}/{model} / {lang_pair} / {lang}")
                            results = process_fn(lang_path)
                            os.makedirs(out_dir, exist_ok=True)
                            with open(out_path, "w") as f:
                                json.dump(results, f)
                            print(f"  -> {out_path}")
