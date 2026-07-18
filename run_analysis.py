#!/usr/bin/env python3
"""Unified analysis driver for MultilingualDynamics.

Usage:
    python run_analysis.py --displacement --all
    python run_analysis.py --displacement                           # relative displacement only
    python run_analysis.py --rotation --all
    python run_analysis.py --displacement --all --rotation --all

    # Plot only:
    python run_analysis.py --plot                                   # plot everything
    python run_analysis.py --displacement --all --plot              # plot all displacement metrics
    python run_analysis.py --displacement --plot                    # plot relative displacement only
"""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from typing import Callable

# group, module, run_fn, plot_fn
METRICS: dict[str, tuple[str, str, str, str]] = {
    "relative-displacement": ("displacement", "relative_displacement", "run", "plot"),
    "curvature": ("displacement", "curvature", "run", "plot"),
    "velocity-direction": ("displacement", "velocity_direction", "run", "plot"),
    "velocity-direction-mean": ("displacement", "velocity_direction", "run", "plot_mean"),
    "procrustes-distance": ("rotation", "procrustes_distance", "run", "plot"),
    "rotation-magnitude": ("rotation", "rotation_magnitude", "run", "plot"),
    "sv-spectrum": ("rotation", "sv_spectrum", "run", "plot"),
    "principal-angles": ("rotation", "principal_angles", "run", "plot"),
}

GROUPS: dict[str, dict] = {
    "displacement": {
        "flag": "displacement",
        "default": "relative-displacement",
    },
    "rotation": {
        "flag": "rotation",
        "default": None,
        "plot_selects_all": True,
    },
}

for group, spec in GROUPS.items():
    spec["metrics"] = [name for name, (g, *_) in METRICS.items() if g == group]


def _call(module: str, fn_name: str, **kwargs) -> None:
    getattr(import_module(f"metrics.{module}"), fn_name)(**kwargs)


def run_metric(name: str, *, force: bool = False) -> None:
    _, module, run_fn, _ = METRICS[name]
    _call(module, run_fn, force=force)


def plot_metric(name: str) -> None:
    _, module, _, plot_fn = METRICS[name]
    _call(module, plot_fn)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run analysis metrics selectively.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    sel = parser.add_argument_group("selection")
    sel.add_argument("--displacement", action="store_true", help="Enable displacement metrics.")
    sel.add_argument("--rotation", action="store_true", help="Enable rotation metrics.")
    sel.add_argument("--all", action="store_true", help="All metrics in enabled group(s).")
    sel.add_argument("--plot", action="store_true", help="Plot only (no computation).")
    sel.add_argument("--force", action="store_true", help="Recompute even if results exist.")

    for name, (group, *_) in METRICS.items():
        if group == "displacement" and name == GROUPS["displacement"]["default"]:
            continue
        sel.add_argument(f"--{name}", action="store_true", help=f"Run {name}.")

    return parser


def _arg(name: str) -> str:
    return name.replace("-", "_")


def resolve_group(args: argparse.Namespace, group: str) -> list[str]:
    spec = GROUPS[group]
    if not getattr(args, spec["flag"]):
        return []

    metrics = spec["metrics"]
    default = spec["default"]
    others = [m for m in metrics if m != default]

    if args.all:
        return list(metrics)

    selected = [m for m in others if getattr(args, _arg(m), False)]
    if selected:
        return selected
    if default:
        return [default]
    if args.plot and spec.get("plot_selects_all"):
        return list(metrics)
    return []


def resolve_metrics(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    if args.plot and not args.displacement and not args.rotation:
        return GROUPS["displacement"]["metrics"], GROUPS["rotation"]["metrics"]
    return resolve_group(args, "displacement"), resolve_group(args, "rotation")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.displacement and not args.rotation and not args.plot:
        parser.print_help()
        sys.exit(1)

    disp_metrics, rot_metrics = resolve_metrics(args)

    if args.rotation and not rot_metrics:
        names = ", ".join(f"--{m}" for m in GROUPS["rotation"]["metrics"])
        print("Error: --rotation requires --all, --plot, or a specific metric flag.")
        print(f"  Available: {names}")
        sys.exit(1)

    action: Callable[[str], None] = plot_metric if args.plot else (
        lambda m: run_metric(m, force=args.force)
    )

    if disp_metrics:
        print("=== Displacement ===")
        for m in disp_metrics:
            action(m)

        from metrics.statistical_tests import run_group, plot_group
        if args.plot:
            plot_group("displacement")
        else:
            run_group("displacement", force=args.force)

    if rot_metrics:
        print("=== Rotation ===")
        all_rotation = set(rot_metrics) == set(GROUPS["rotation"]["metrics"])
        if not args.plot and all_rotation:
            from metrics.all_rotation import run as run_all_rotation
            print("  (using combined single-pass rotation runner)")
            run_all_rotation(force=args.force)
        else:
            for m in rot_metrics:
                action(m)

        from metrics.statistical_tests import run_group, plot_group
        if args.plot:
            plot_group("rotation")
        else:
            run_group("rotation", force=args.force)

    print("Done.")


if __name__ == "__main__":
    main()
