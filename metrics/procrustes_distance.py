"""Procrustes distance: per-token residual after optimal rigid alignment per layer transition."""

from analysis.rotation import get_all_rotation_metrics_per_layer
from metrics import run_metric
from metrics.common import plot_task_phases, process_activation_dir

METRIC = "procrustes_distance"
RESULTS_DIR = f"results/{METRIC}"
PLOTS_DIR = f"results/plots/{METRIC}"


def process(act_dir: str) -> dict:
    return process_activation_dir(
        act_dir,
        lambda data: get_all_rotation_metrics_per_layer(data)["procrustes_residual"],
    )


def plot() -> None:
    plot_task_phases(
        RESULTS_DIR, PLOTS_DIR, f"{METRIC}.json",
        title="Procrustes Residual",
        ylabel=r"Mean Procrustes Residual",
        tag=METRIC,
        aggregate="pooled",
    )


def run(force=False) -> None:
    run_metric(METRIC, process, skip_existing=not force)


if __name__ == "__main__":
    run()
