"""Tests for displacement depth modulation and rotation equivalence."""

import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import metrics.statistical_tests as statistical_tests
from metrics.statistical_tests import compute_depth_validation


def _condition_matrices(rng, profile, noise=0.01):
    return {
        "coding:easy": np.stack([
            profile + noise * rng.normal(size=len(profile)) for _ in range(24)
        ]),
        "translation:de-en/de": np.stack([
            profile + noise * rng.normal(size=len(profile)) for _ in range(20)
        ]),
    }


def _synthetic_matrices(rotation_profile=None):
    rng = np.random.default_rng(42)
    depth = np.linspace(0, 1, 14)
    displacement = 0.3 + 0.8 * (depth - 0.5) ** 2
    if rotation_profile is None:
        rotation_profile = np.ones_like(depth)
    residual = 0.2 + 1.1 * depth**2
    concentration = 0.4 + 0.15 * np.sin(2 * np.pi * depth)
    return {
        "relative_displacement": {
            "test/model": {
                "input": _condition_matrices(rng, displacement),
                "generation": _condition_matrices(rng, 0.8 * displacement),
            }
        },
        "rotation_magnitude": {
            "test/model": {
                "input": _condition_matrices(rng, rotation_profile, noise=0.001),
                "generation": _condition_matrices(
                    rng, 1.2 * rotation_profile, noise=0.001
                ),
            }
        },
        "procrustes_residual": {
            "test/model": {
                "input": _condition_matrices(rng, residual),
                "generation": _condition_matrices(rng, 1.3 * residual),
            }
        },
        "angle_concentration": {
            "test/model": {
                "input": _condition_matrices(rng, concentration, noise=0.002),
                "generation": _condition_matrices(
                    rng, 0.9 * concentration, noise=0.002
                ),
            }
        },
    }


class TestDepthStructureValidation(unittest.TestCase):
    def test_modulated_displacement_and_constant_rotation_pass(self):
        result = compute_depth_validation(
            _synthetic_matrices(), n_resamples=200, seed=7
        )
        self.assertEqual(result["analysis"], "depth_structure_validation")
        self.assertEqual(len(result["results"]), 8)
        displacement = [
            row for row in result["results"]
            if row["metric"] == "relative_displacement"
        ]
        rotation = [
            row for row in result["results"]
            if row["metric"] == "rotation_magnitude"
        ]
        self.assertTrue(all(row["passes"] for row in displacement))
        self.assertTrue(all(row["effect"] > row["null_median"] for row in displacement))
        self.assertTrue(all(row["passes"] for row in rotation))
        self.assertTrue(all(row["upper95"] < 0.03 for row in rotation))
        secondary = [
            row for row in result["results"]
            if row["metric"] in {"procrustes_residual", "angle_concentration"}
        ]
        self.assertTrue(all(row["passes"] for row in secondary))
        self.assertTrue(all(row["effect"] > row["null_median"] for row in secondary))
        self.assertEqual(len(result["dominant_peaks"]), 6)
        residual_peaks = [
            row for row in result["dominant_peaks"]
            if row["metric"] == "procrustes_residual"
        ]
        self.assertTrue(all(row["dominant_region"] == "late" for row in residual_peaks))
        slowdown = result["middle_slowdown"]["results"]
        self.assertEqual(len(slowdown), 4)
        self.assertTrue(all(row["effect"] > 0 for row in slowdown))
        self.assertTrue(all(row["passes"] for row in slowdown))
        json.dumps(result, allow_nan=False)

    def test_rotation_above_three_percent_fails_equivalence(self):
        depth = np.linspace(0, 1, 14)
        varying_rotation = 1.0 + 0.08 * depth
        result = compute_depth_validation(
            _synthetic_matrices(varying_rotation), n_resamples=200, seed=11
        )
        rotation = [
            row for row in result["results"]
            if row["metric"] == "rotation_magnitude"
        ]
        self.assertTrue(all(row["effect"] > 0.03 for row in rotation))
        self.assertTrue(all(not row["passes"] for row in rotation))

    def test_analysis_is_deterministic(self):
        kwargs = {"n_resamples": 100, "seed": 13}
        first = compute_depth_validation(_synthetic_matrices(), **kwargs)
        second = compute_depth_validation(_synthetic_matrices(), **kwargs)
        self.assertEqual(first, second)

    def test_tables_and_plot_are_generated(self):
        validation = compute_depth_validation(
            _synthetic_matrices(), n_resamples=100, seed=19
        )
        with tempfile.TemporaryDirectory() as directory:
            stats_dir = os.path.join(directory, "stats")
            plots_dir = os.path.join(directory, "plots")
            with (
                mock.patch.object(statistical_tests, "STATS_DIR", stats_dir),
                mock.patch.object(statistical_tests, "PLOTS_DIR", plots_dir),
            ):
                statistical_tests._write_tables(validation)
                statistical_tests.plot_validation(validation)
            for path in (
                os.path.join(stats_dir, "depth_structure_table.csv"),
                os.path.join(stats_dir, "depth_structure_table.tex"),
                os.path.join(stats_dir, "benchmark_summary_table.csv"),
                os.path.join(stats_dir, "benchmark_summary_table.tex"),
                os.path.join(stats_dir, "dominant_peak_table.csv"),
                os.path.join(stats_dir, "peak_summary_table.tex"),
                os.path.join(stats_dir, "dominant_peak_by_model_table.tex"),
                os.path.join(stats_dir, "middle_slowdown_table.csv"),
                os.path.join(stats_dir, "middle_slowdown_summary.tex"),
                os.path.join(plots_dir, "depth_structure_validation.png"),
                os.path.join(plots_dir, "rotation_structure_validation.png"),
                os.path.join(plots_dir, "dominant_peak_layers.png"),
                os.path.join(plots_dir, "middle_layer_slowdown.png"),
            ):
                self.assertTrue(os.path.isfile(path))
                self.assertGreater(os.path.getsize(path), 0)


if __name__ == "__main__":
    unittest.main()
