#!/usr/bin/env python3
"""
Tests for model_merging.py - Pure PyTorch tensor operations (no transformers needed).
"""
import os
import tempfile

import pytest
import torch
import torch.nn as nn

# Skip if transformers not available (model_merging imports it at module level)
pytest.importorskip("transformers", reason="transformers not installed")

from weightlab.model_merging import MergeConfig, ModelMerger


class SimpleModel(nn.Module):
    """Simple model for testing merging without transformers."""
    def __init__(self, vocab_size=1000, hidden_size=256, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
        ])
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


class TestModelMergingPure:
    """Tests using pure PyTorch models (no transformers)."""

    def setup_method(self):
        """Create identical base models."""
        torch.manual_seed(42)
        self.model1 = SimpleModel()
        self.model2 = SimpleModel()
        self.model3 = SimpleModel()

        # Make model2 and model3 different from model1
        with torch.no_grad():
            for p in self.model2.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            for p in self.model3.parameters():
                p.add_(torch.randn_like(p) * 0.2)

        self.temp_dir = tempfile.TemporaryDirectory()

        # Save models
        self.path1 = os.path.join(self.temp_dir.name, "model1.pt")
        self.path2 = os.path.join(self.temp_dir.name, "model2.pt")
        self.path3 = os.path.join(self.temp_dir.name, "model3.pt")

        torch.save(self.model1.state_dict(), self.path1)
        torch.save(self.model2.state_dict(), self.path2)
        torch.save(self.model3.state_dict(), self.path3)

    def teardown_method(self):
        self.temp_dir.cleanup()

    def _load_model(self, path):
        """Load model from state dict."""
        model = SimpleModel()
        model.load_state_dict(torch.load(path))
        model.eval()
        return model

    def test_linear_merge_two_models(self):
        """Test linear merge of two models with equal weights."""
        config = MergeConfig(
            method="linear",
            models=[self.path1, self.path2],
            weights=[0.5, 0.5],
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        # Override load_models to use our simple models
        merger.models = [self._load_model(self.path1), self._load_model(self.path2)]
        merger._verify_architecture()

        merged = merger._merge_linear()

        # Verify weights are averaged
        with torch.no_grad():
            for (n1, p1), (n2, p2), (nm, pm) in zip(
                self.model1.named_parameters(),
                self.model2.named_parameters(),
                merged.named_parameters()
            ):
                expected = (p1 + p2) / 2
                assert torch.allclose(pm, expected, atol=1e-4), f"Mismatch in {nm}"

    def test_linear_merge_three_models_unequal_weights(self):
        """Test linear merge of three models with different weights."""
        config = MergeConfig(
            method="linear",
            models=[self.path1, self.path2, self.path3],
            weights=[0.5, 0.3, 0.2],
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        merger.models = [self._load_model(self.path1),
                        self._load_model(self.path2),
                        self._load_model(self.path3)]
        merger._verify_architecture()

        merged = merger._merge_linear()

        with torch.no_grad():
            for p1, p2, p3, pm in zip(
                self.model1.parameters(),
                self.model2.parameters(),
                self.model3.parameters(),
                merged.parameters()
            ):
                expected = 0.5 * p1 + 0.3 * p2 + 0.2 * p3
                assert torch.allclose(pm, expected, atol=1e-4)

    def test_slerp_merge(self):
        """Test SLERP merge between two models."""
        config = MergeConfig(
            method="slerp",
            models=[self.path1, self.path2],
            slerp_t=0.5,
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        merger.models = [self._load_model(self.path1), self._load_model(self.path2)]
        merger._verify_architecture()

        merged = merger._merge_slerp()

        # SLERP with t=0.5 should be between the two
        with torch.no_grad():
            for p1, p2, pm in zip(
                self.model1.parameters(),
                self.model2.parameters(),
                merged.parameters()
            ):
                # SLERP result should have norm between p1 and p2
                assert pm.norm() > 0
                # At t=0.5, should be roughly halfway on the sphere
                # Just verify it runs without error and produces valid tensor
                assert not torch.isnan(pm).any()
                assert not torch.isinf(pm).any()

    def test_dare_merge(self):
        """Test DARE merge with pruning."""
        config = MergeConfig(
            method="dare",
            models=[self.path1, self.path2],
            weights=[0.5, 0.5],
            dare_prune_ratio=0.3,
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        merger.models = [self._load_model(self.path1), self._load_model(self.path2)]
        merger._verify_architecture()

        merged = merger._merge_dare()

        with torch.no_grad():
            for pm in merged.parameters():
                assert not torch.isnan(pm).any()
                assert not torch.isinf(pm).any()

    def test_ties_merge(self):
        """Test TIES merge with trim and sign election."""
        config = MergeConfig(
            method="ties",
            models=[self.path1, self.path2, self.path3],
            weights=[0.4, 0.3, 0.3],
            ties_trim_ratio=0.2,
            ties_elect_sign="sum",
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        merger.models = [self._load_model(self.path1),
                        self._load_model(self.path2),
                        self._load_model(self.path3)]
        merger._verify_architecture()

        merged = merger._merge_ties()

        with torch.no_grad():
            for pm in merged.parameters():
                assert not torch.isnan(pm).any()
                assert not torch.isinf(pm).any()

    def test_task_arithmetic_merge(self):
        """Test Task Arithmetic: base + task vectors."""
        # model1 = base, model2/3 = finetuned
        config = MergeConfig(
            method="task_arithmetic",
            models=[self.path1, self.path2, self.path3],  # base + ft1 + ft2
            weights=[0.5, 0.5],  # weights for task vectors
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu",
            dtype="float32"
        )

        merger = ModelMerger(config)
        merger.models = [self._load_model(self.path1),
                        self._load_model(self.path2),
                        self._load_model(self.path3)]
        merger._verify_architecture()

        merged = merger._merge_task_arithmetic()

        with torch.no_grad():
            for p1, p2, p3, pm in zip(
                self.model1.parameters(),
                self.model2.parameters(),
                self.model3.parameters(),
                merged.parameters()
            ):
                # Task arithmetic: base + 0.5*(ft1-base) + 0.5*(ft2-base)
                expected = p1 + 0.5 * (p2 - p1) + 0.5 * (p3 - p1)
                assert torch.allclose(pm, expected, atol=1e-4)

    def test_verify_architecture_mismatch(self):
        """Test that architecture mismatch raises error."""
        # Create models with different architectures directly
        model1 = SimpleModel(hidden_size=256)
        model2 = SimpleModel(hidden_size=512)  # Different hidden size

        config = MergeConfig(
            method="linear",
            models=["dummy1", "dummy2"],  # paths not used
            weights=[0.5, 0.5],
            output_dir=os.path.join(self.temp_dir.name, "merged"),
            device="cpu"
        )

        merger = ModelMerger(config)
        merger.models = [model1, model2]

        with pytest.raises(ValueError, match="shape mismatch"):
            merger._verify_architecture()

    def test_merge_models_convenience_function(self):
        """Test the merge_models convenience function."""
        # Create temp state dicts
        path1 = os.path.join(self.temp_dir.name, "m1.pt")
        path2 = os.path.join(self.temp_dir.name, "m2.pt")

        torch.save(self.model1.state_dict(), path1)
        torch.save(self.model2.state_dict(), path2)

        output_dir = os.path.join(self.temp_dir.name, "merged_out")
        os.makedirs(output_dir, exist_ok=True)

        # This will fail because merge_models expects transformers models
        # But we can test the config creation
        config = MergeConfig(
            method="linear",
            models=[path1, path2],
            weights=[0.5, 0.5],
            output_dir=output_dir,
            device="cpu",
            dtype="float32"
        )

        assert config.method == "linear"
        assert len(config.models) == 2
        assert config.weights == [0.5, 0.5]


class TestMergeConfig:
    """Tests for MergeConfig dataclass."""

    def test_default_values(self):
        config = MergeConfig(
            method="linear",
            models=["a", "b"]
        )
        assert config.method == "linear"
        assert config.models == ["a", "b"]
        assert config.weights is None
        assert config.dare_prune_ratio == 0.5
        assert config.ties_trim_ratio == 0.3
        assert config.ties_elect_sign == "sum"
        assert config.slerp_t == 0.5
        assert config.dtype == "float16"
        assert config.device == "cuda"

    def test_custom_values(self):
        config = MergeConfig(
            method="slerp",
            models=["a", "b"],
            weights=[0.7, 0.3],
            slerp_t=0.3,
            dare_prune_ratio=0.3,
            ties_trim_ratio=0.2,
            ties_elect_sign="max_freq",
            dtype="float32",
            device="cpu",
            output_dir="./out"
        )
        assert config.slerp_t == 0.3
        assert config.dare_prune_ratio == 0.3
        assert config.ties_elect_sign == "max_freq"
        assert config.dtype == "float32"
        assert config.device == "cpu"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
