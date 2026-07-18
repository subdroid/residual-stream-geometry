"""Combined rotation metrics runner — computes all rotation metrics in one pass.

All metrics are O(d²) per layer (no eigenvalue decompositions or SVDs).
The only O(d³) step is the polar-factor computation for the Procrustes
rotation, done via Newton-Schulz on GPU/MPS or QR iteration on CPU.
"""

import os
import re
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

from analysis.rotation import get_all_rotation_metrics_per_layer
from metrics import OUTPUT_DIR, RESULTS_BASE


def _model_param_size(model_name: str) -> float:
    """Extract parameter size (in billions) from model name for sorting."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", model_name)
    if m:
        return float(m.group(1))
    return 0.0

METRIC_NAMES = [
    "procrustes_distance",
    "rotation_magnitude",
    "angle_stats",
    "sv_stats",
]


def _process_file(path):
    """Process a single .npz file, return combined rotation metrics."""
    try:
        data = np.load(path)["data"]
    except Exception as e:
        print(f"  Skipping {path}: {e}")
        return None
    return get_all_rotation_metrics_per_layer(data)


def _remap_combined_to_individual(combined):
    """Remap combined results dict to per-metric dicts."""
    return {
        "procrustes_distance": combined["procrustes_residual"],
        "rotation_magnitude": combined["rotation_magnitude"],
        "angle_stats": combined["angle_stats"],
        "sv_stats": combined["sv_stats"],
    }


def _process_act_dir(act_dir, max_workers=4):
    """Process all activation files in a directory."""
    input_files = [f for f in os.listdir(act_dir) if f.endswith(".npz") and "_input_" in f]
    gen_files = [f for f in os.listdir(act_dir) if f.endswith(".npz") and "_step_" in f]

    results = {m: {"input": {}, "generation": {}} for m in METRIC_NAMES}

    def _process_batch(files, phase, desc):
        paths = [os.path.join(act_dir, f) for f in files]
        if max_workers <= 1:
            outputs = [_process_file(p) for p in tqdm(paths, desc=desc)]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                outputs = list(tqdm(
                    pool.map(_process_file, paths),
                    total=len(paths),
                    desc=desc,
                ))
        for fname, combined in zip(files, outputs):
            if combined is None:
                continue
            mapped = _remap_combined_to_individual(combined)
            for metric_name in METRIC_NAMES:
                results[metric_name][phase][fname] = mapped[metric_name]

    _process_batch(input_files, "input", f"  {os.path.basename(act_dir)} [input]")
    _process_batch(gen_files, "generation", f"  {os.path.basename(act_dir)} [generation]")

    return results


def _save_metric(results_dir, metric_name, task, vendor, model, data,
                 *subdirs):
    """Save a single metric's JSON result file."""
    out_dir = os.path.join(results_dir, metric_name, task, vendor, model, *subdirs)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{metric_name}.json")
    with open(out_path, "w") as f:
        json.dump(data, f)
    return out_path


def run(force=False, max_workers=4):
    """Walk output directories and compute all rotation metrics in one pass.

    Parameters
    ----------
    max_workers : int
        Maximum threads for parallel file processing.
    """
    for task in sorted(os.listdir(OUTPUT_DIR)):
        task_path = os.path.join(OUTPUT_DIR, task)
        if not os.path.isdir(task_path):
            continue

        print(f"\n=== Task: {task} (combined rotation) ===")

        for vendor in sorted(os.listdir(task_path)):
            vendor_path = os.path.join(task_path, vendor)
            if not os.path.isdir(vendor_path):
                continue

            models = [m for m in os.listdir(vendor_path)
                      if os.path.isdir(os.path.join(vendor_path, m))]
            models.sort(key=_model_param_size, reverse=True)

            for model in models:
                model_path = os.path.join(vendor_path, model)

                if task == "coding":
                    for difficulty in sorted(os.listdir(model_path)):
                        diff_path = os.path.join(model_path, difficulty)
                        if not os.path.isdir(diff_path):
                            continue

                        all_exist = all(
                            os.path.isfile(os.path.join(
                                RESULTS_BASE, m, task, vendor, model,
                                difficulty, f"{m}.json"))
                            for m in METRIC_NAMES
                        )
                        if not force and all_exist:
                            print(f"\n  {vendor}/{model} / {difficulty}  [skip]")
                            continue

                        print(f"\n  {vendor}/{model} / {difficulty}")
                        all_results = _process_act_dir(diff_path, max_workers)
                        for metric_name in METRIC_NAMES:
                            path = _save_metric(
                                RESULTS_BASE, metric_name, task, vendor, model,
                                all_results[metric_name],
                                    difficulty,
                            )
                            print(f"  -> {path}")

                elif task == "translation":
                    for lang_pair in sorted(os.listdir(model_path)):
                        lp_path = os.path.join(model_path, lang_pair)
                        if not os.path.isdir(lp_path):
                            continue
                        for lang in sorted(os.listdir(lp_path)):
                            lang_path = os.path.join(lp_path, lang)
                            if not os.path.isdir(lang_path):
                                continue

                            all_exist = all(
                                os.path.isfile(os.path.join(
                                    RESULTS_BASE, m, task, vendor, model,
                                    lang_pair, lang, f"{m}.json"))
                                for m in METRIC_NAMES
                            )
                            if not force and all_exist:
                                print(f"\n  {vendor}/{model} / {lang_pair} / {lang}  [skip]")
                                continue

                            print(f"\n  {vendor}/{model} / {lang_pair} / {lang}")
                            all_results = _process_act_dir(lang_path, max_workers)
                            for metric_name in METRIC_NAMES:
                                path = _save_metric(
                                    RESULTS_BASE, metric_name, task, vendor, model,
                                    all_results[metric_name],
                                    lang_pair, lang,
                                )
                                print(f"  -> {path}")
