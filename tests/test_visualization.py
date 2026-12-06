#!/usr/bin/env python3
"""
Tests for visualization.py - Weight visualization.
"""
import os
import tempfile

import pytest
import torch

from weightlab.visualization import WeightVisualizer


class TestWeightVisualizer:
    """Tests for WeightVisualizer."""

    def setup_method(self):
        self.viz = WeightVisualizer(output_dir="./test_viz_output")

    def teardown_method(self):
        import shutil
        if os.path.exists("./test_viz_output"):
            shutil.rmtree("./test_viz_output")

    def test_plot_weight_distribution(self):
        """Test weight distribution plotting."""
        weights = {
            "layer1.weight": torch.randn(100, 100),
            "layer2.weight": torch.randn(50, 50),
        }

        self.viz.plot_weight_distribution(weights, title="Test", save_name="test_dist.png")

        assert os.path.exists("./test_viz_output/test_dist.png")

    def test_plot_weight_distribution_with_filter(self):
        """Test weight distribution plotting with layer filter."""
        weights = {
            "layer1.weight": torch.randn(100, 100),
            "layer2.bias": torch.randn(50),
            "output.weight": torch.randn(1000, 512),
        }

        self.viz.plot_weight_distribution(
            weights,
            title="Filtered",
            save_name="test_filtered.png",
            layers_filter=["layer1.weight", "output.weight"]
        )

        assert os.path.exists("./test_viz_output/test_filtered.png")

    def test_plot_weight_stats_evolution(self):
        """Test weight stats evolution plotting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create fake analysis files matching expected format
            import json
            for step in [0, 100, 200]:
                data = {
                    "step": step,
                    "tensor_stats": {
                        "layer1.weight": {"mean": 0.01, "std": 0.1, "entropy": 5.0, "unique_ratio": 0.9},
                        "layer2.weight": {"mean": -0.01, "std": 0.05, "entropy": 4.5, "unique_ratio": 0.85},
                    }
                }
                with open(os.path.join(tmpdir, f"analysis_step_{step}.json"), "w") as f:
                    json.dump(data, f)

            self.viz.plot_weight_stats_evolution(tmpdir, save_name="test_evolution.png")

            assert os.path.exists("./test_viz_output/test_evolution.png")

    def test_plot_model_comparison(self):
        """Test model comparison plotting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            import json
            data = {
                "differences": {
                    "layer1.weight": {"mean_abs_diff": 0.01, "max_abs_diff": 0.1, "cosine_sim": 0.99},
                    "layer2.weight": {"mean_abs_diff": 0.05, "max_abs_diff": 0.2, "cosine_sim": 0.95},
                }
            }
            diff_file = os.path.join(tmpdir, "diff_test.json")
            with open(diff_file, "w") as f:
                json.dump(data, f)

            self.viz.plot_model_comparison(diff_file, save_name="test_diff.png")

            assert os.path.exists("./test_viz_output/test_diff.png")

    def test_plot_training_curves(self):
        """Test training curves plotting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = {
                "log_history": [
                    {"step": i, "loss": 2.0 - i * 0.01, "learning_rate": 1e-4 * (0.9 ** i)}
                    for i in range(100)
                ]
            }
            state_file = os.path.join(tmpdir, "trainer_state.json")
            import json
            with open(state_file, "w") as f:
                json.dump(state, f)

            self.viz.plot_training_curves(state_file, save_name="test_curves.png")

            assert os.path.exists("./test_viz_output/test_curves.png")

    def test_plot_quantization_comparison(self):
        """Test quantization comparison plotting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            import json
            data = {
                "quantized": {
                    "perplexity": {"perplexity": 15.5},
                    "mmlu": {"overall_accuracy": 0.65},
                },
                "fp16": {
                    "perplexity": {"perplexity": 14.2},
                    "mmlu": {"overall_accuracy": 0.68},
                }
            }
            quant_file = os.path.join(tmpdir, "quantization_results.json")
            with open(quant_file, "w") as f:
                json.dump(data, f)

            self.viz.plot_quantization_comparison(quant_file, save_name="test_quant.png")

            assert os.path.exists("./test_viz_output/test_quant.png")

    def test_plot_merge_analysis(self):
        """Test merge analysis plotting."""
        with tempfile.TemporaryDirectory() as tmpdir:
            import json
            # Use naming convention expected by plot_merge_analysis: baseline and post_*
            for label in ["baseline", "post_merge"]:
                data = {
                    "step": label,
                    "tensor_stats": {
                        "layer1.weight": {"entropy": 5.0, "std": 0.1},
                        "layer2.weight": {"entropy": 4.5, "std": 0.05},
                    }
                }
                with open(os.path.join(tmpdir, f"analysis_step_{label}.json"), "w") as f:
                    json.dump(data, f)

            self.viz.plot_merge_analysis(tmpdir, save_name="test_merge.png")

            assert os.path.exists("./test_viz_output/test_merge.png")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
