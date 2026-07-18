"""Discrete curvature: κ(l) = ||a(l)|| / ||v(l)||^2 per token per layer transition."""

from analysis.displacement import get_curvature
from metrics import run_metric
from metrics.common import plot_task_phases, process_activation_dir

METRIC = "curvature"
RESULTS_DIR = f"results/{METRIC}"
PLOTS_DIR = f"results/plots/{METRIC}"


def process(act_dir: str) -> dict:
    return process_activation_dir(
        act_dir,
        lambda data: get_curvature(data).cpu().tolist(),
    )


def plot() -> None:
    plot_task_phases(
        RESULTS_DIR, PLOTS_DIR, f"{METRIC}.json",
        title="Curvature",
        ylabel=r"Mean Curvature $\kappa_l$",
        tag=METRIC,
        aggregate="pooled",
    )


def run(force=False) -> None:
    run_metric(METRIC, process, skip_existing=not force)


if __name__ == "__main__":
    run()
