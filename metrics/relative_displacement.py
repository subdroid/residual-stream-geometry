"""Relative displacement: ||v(l)|| / ||h(l)|| per token per layer transition."""

from analysis.displacement import get_relative_displacement
from metrics import run_metric
from metrics.common import plot_task_phases, process_activation_dir

METRIC = "relative_displacement"
RESULTS_DIR = f"results/{METRIC}"
PLOTS_DIR = f"results/plots/{METRIC}"


def process(act_dir: str) -> dict:
    return process_activation_dir(
        act_dir,
        lambda data: get_relative_displacement(data).cpu().tolist(),
    )


def plot() -> None:
    plot_task_phases(
        RESULTS_DIR,
        PLOTS_DIR,
        f"{METRIC}.json",
        title="Relative Displacement",
        ylabel=r"Mean $\|\Delta h\| / \|h\|$",
        subtitle="[norm-normalized, mean ± 1σ across sequences]",
        tag=METRIC,
    )


def run(force=False) -> None:
    run_metric(METRIC, process, skip_existing=not force)


if __name__ == "__main__":
    run()
