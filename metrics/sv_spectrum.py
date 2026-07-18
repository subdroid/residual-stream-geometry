"""SV spectrum metrics: effective rank proxy, spectral norm, and Frobenius norm."""

from metrics.common import plot_submetrics

RESULTS_DIR = "results/sv_stats"
PLOTS_DIR = "results/plots/sv_spectrum"
JSON_NAME = "sv_stats.json"

SUBMETRICS = [
    ("effective_rank_proxy", "effective_rank_proxy",
     "Stable rank (||H||²_F / ||H||²₂)", "Stable Rank"),
    ("spectral_norm", "spectral_norm",
     "Spectral norm ||H||₂", "Cross-Covariance Spectral Norm"),
    ("frobenius_norm", "frobenius_norm",
     "Frobenius norm ||H||_F", "Cross-Covariance Frobenius Norm"),
]


def plot() -> None:
    plot_submetrics(RESULTS_DIR, PLOTS_DIR, JSON_NAME, SUBMETRICS, tag="sv_spectrum")


def run(force=False) -> None:
    print("  [sv_spectrum] results are written by --rotation --all; nothing to compute here.")


if __name__ == "__main__":
    plot()
