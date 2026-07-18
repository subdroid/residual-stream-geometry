#!/usr/bin/env python3
"""Evaluate translation and coding task outputs from run_capture.py.

Usage:
    python run_eval.py --translation          # evaluate translation only
    python run_eval.py --coding               # evaluate coding only
    python run_eval.py --all                  # evaluate both
    python run_eval.py --all --force          # recompute even if results exist
"""

from __future__ import annotations

import argparse
import json
import os
import sys

RESULTS_DIR = "results/eval"


def _result_path(task, model_name):
    vendor_model = model_name  # e.g. "google/gemma-2-2b-it" -> "google/gemma-2-2b-it"
    return os.path.join(RESULTS_DIR, task, vendor_model, "eval.json")


def _all_results_exist(task, model_names):
    return all(os.path.isfile(_result_path(task, m)) for m in model_names)


def run_translation_eval(run_hist, force=False):
    """Evaluate translation outputs."""
    from eval.translation import evaluate_translation

    translation_hist = run_hist.get("translation", {})
    if not translation_hist:
        print("No translation data in run_hist.json")
        return

    if not force and _all_results_exist("translation", translation_hist.keys()):
        print("Translation eval results already exist, skipping. Use --force to recompute.")
        return

    with open("data/processed_data_europarl.json") as f:
        parallel_data = json.load(f)

    print("\n=== Translation Evaluation ===")
    results = evaluate_translation(run_hist, parallel_data)

    for model_name, model_results in results.items():
        out_path = _result_path("translation", model_name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(model_results, f, indent=2)
        print(f"  -> {out_path}")


def run_coding_eval(run_hist, force=False):
    """Evaluate coding outputs."""
    from eval.coding import evaluate_coding

    coding_hist = run_hist.get("coding", {})
    if not coding_hist:
        print("No coding data in run_hist.json")
        return

    if not force and _all_results_exist("coding", coding_hist.keys()):
        print("Coding eval results already exist, skipping. Use --force to recompute.")
        return

    with open("data/processed_coding_data.json") as f:
        coding_data = json.load(f)

    print("\n=== Coding Evaluation ===")
    results = evaluate_coding(run_hist, coding_data)

    for model_name, model_results in results.items():
        out_path = _result_path("coding", model_name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(model_results, f, indent=2)
        print(f"  -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate translation and coding task outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--translation", action="store_true", help="Evaluate translation task.")
    parser.add_argument("--coding", action="store_true", help="Evaluate coding task.")
    parser.add_argument("--all", action="store_true", help="Evaluate both tasks.")
    parser.add_argument("--force", action="store_true", help="Recompute even if results exist.")
    args = parser.parse_args()

    if not args.translation and not args.coding and not args.all:
        parser.print_help()
        sys.exit(1)

    run_translation = args.all or args.translation
    run_coding = args.all or args.coding

    run_hist_path = "run_hist.json"
    if not os.path.isfile(run_hist_path):
        print(f"Error: {run_hist_path} not found. Run run_capture.py first.")
        sys.exit(1)

    with open(run_hist_path) as f:
        run_hist = json.load(f)

    if run_translation:
        run_translation_eval(run_hist, force=args.force)

    if run_coding:
        run_coding_eval(run_hist, force=args.force)

    print("\nDone.")


if __name__ == "__main__":
    main()
