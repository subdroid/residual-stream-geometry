"""Principal rotation angles per layer transition."""

from metrics.common import plot_submetrics

RESULTS_DIR = "results/angle_stats"
PLOTS_DIR = "results/plots/principal_angles"
JSON_NAME = "angle_stats.json"

SUBMETRICS = [
    ("mean_angle", "mean", "Mean rotation angle (rad)", "Mean Rotation Angle (from trace)"),
    ("max_angle", "max", "Max rotation angle (rad)", "Max Rotation Angle (from spectral norm)"),
    ("angle_concentration", "concentration",
     "Angle concentration (||R-I||²_F / (n·σ₁²))", "Rotation Angle Concentration"),
]


def plot() -> None:
    plot_submetrics(RESULTS_DIR, PLOTS_DIR, JSON_NAME, SUBMETRICS, tag="principal_angles")


def run(force=False) -> None:
    print("  [principal_angles] results are written by --rotation --all; nothing to compute here.")


if __name__ == "__main__":
    plot()
