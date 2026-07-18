"""Velocity direction consistency: cos(v(l), v(l+1)) per token per layer transition."""

from analysis.displacement import get_velocity_direction_consistency
from metrics import run_metric
from metrics.common import plot_task_phases, process_activation_dir

METRIC = "velocity_direction"
RESULTS_DIR = f"results/{METRIC}"
PLOTS_DIR = f"results/plots/{METRIC}"


def process(act_dir: str) -> dict:
    return process_activation_dir(
        act_dir,
        lambda data: get_velocity_direction_consistency(data).cpu().tolist(),
    )


def plot() -> None:
    plot_task_phases(
        RESULTS_DIR, PLOTS_DIR, f"{METRIC}.json",
        title="Velocity Direction Consistency",
        ylabel=r"Mean $\cos(v_l, v_{l+1})$",
        tag=METRIC,
        aggregate="pooled",
    )


def plot_mean() -> None:
    plot_task_phases(
        RESULTS_DIR,
        f"{PLOTS_DIR}/mean",
        f"{METRIC}.json",
        title="Mean Velocity Direction Consistency",
        ylabel=r"Mean $\cos(v_l, v_{l+1})$",
        tag=f"{METRIC}_mean",
        aggregate="pooled",
        ylim=(-1, 1),
    )


def run(force=False) -> None:
    run_metric(METRIC, process, skip_existing=not force)


if __name__ == "__main__":
    run()
