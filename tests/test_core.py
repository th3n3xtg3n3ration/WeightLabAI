#!/usr/bin/env python3
"""
Unit tests for WeightLab AI core modules.
"""
import os
import tempfile

import numpy as np
import pytest
import torch

from weightlab.integrity_check import CheckStatus, IntegrityChecker
from weightlab.model_builder import ModelBuilder, create_transformer_spec
from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec
from weightlab.weight_scanner import WeightScanner


class TestTensorEngine:
    """Tests for TensorEngine."""

    def setup_method(self):
        self.engine = TensorEngine(device="cpu")
        self.engine.set_seed(42)

    def test_create_tensor_random(self):
        spec = TensorSpec("test", (10, 10), DType.FP32, InitMethod.RANDOM, seed=42)
        tensor = self.engine.create_tensor(spec)

        assert tensor.shape == (10, 10)
        assert tensor.dtype == torch.float32
        assert not torch.isnan(tensor).any()
        assert not torch.isinf(tensor).any()

    def test_create_tensor_xavier_uniform(self):
        spec = TensorSpec("test", (100, 100), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)
        tensor = self.engine.create_tensor(spec)

        assert tensor.shape == (100, 100)
        # Xavier uniform - check it's initialized (non-zero, reasonable range)
        assert tensor.std().item() > 0
        assert tensor.std().item() < 1.0
        assert not torch.isnan(tensor).any()
        assert not torch.isinf(tensor).any()

    def test_create_tensor_kaiming_normal(self):
        spec = TensorSpec("test", (100, 100), DType.FP32, InitMethod.KAIMING_NORMAL, seed=42)
        tensor = self.engine.create_tensor(spec)

        assert tensor.shape == (100, 100)
        # Kaiming normal for ReLU
        fan_in = 100
        expected_std = np.sqrt(2.0 / fan_in)
        actual_std = tensor.std().item()
        assert abs(actual_std - expected_std) < 0.01

    def test_create_tensor_zeros(self):
        spec = TensorSpec("test", (10, 10), DType.FP32, InitMethod.ZEROS)
        tensor = self.engine.create_tensor(spec)

        assert torch.allclose(tensor, torch.zeros_like(tensor))

    def test_create_tensor_ones(self):
        spec = TensorSpec("test", (10, 10), DType.FP32, InitMethod.ONES)
        tensor = self.engine.create_tensor(spec)

        assert torch.allclose(tensor, torch.ones_like(tensor))

    def test_dtype_conversion(self):
        for dtype in [DType.FP32, DType.BF16, DType.FP16]:
            spec = TensorSpec("test", (10, 10), dtype, InitMethod.XAVIER_UNIFORM, seed=42)
            tensor = self.engine.create_tensor(spec)
            assert tensor.dtype == dtype.value

    def test_seed_reproducibility(self):
        spec = TensorSpec("test", (10, 10), DType.FP32, InitMethod.RANDOM, seed=123)
        t1 = self.engine.create_tensor(spec)
        t2 = self.engine.create_tensor(spec)
        assert torch.allclose(t1, t2)

    def test_save_load_safetensors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")

            specs = [
                TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
                TensorSpec("b1", (10,), DType.FP32, InitMethod.ZEROS, seed=43),
            ]
            tensors = self.engine.create_tensors(specs)
            self.engine.save_safetensors(path, tensors)

            loaded = self.engine.load_safetensors(path)

            assert set(loaded.keys()) == set(tensors.keys())
            for k in tensors:
                assert torch.allclose(loaded[k], tensors[k])

    def test_get_tensor_info(self):
        spec = TensorSpec("test", (100, 100), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)
        tensor = self.engine.create_tensor(spec)
        info = self.engine.get_tensor_info(tensor)

        assert info["shape"] == (100, 100)
        assert info["dtype"] == "torch.float32"
        assert info["numel"] == 10000
        assert "mean" in info
        assert "std" in info
        assert "min" in info
        assert "max" in info


class TestWeightScanner:
    """Tests for WeightScanner."""

    def setup_method(self):
        self.scanner = WeightScanner(device="cpu")
        self.engine = TensorEngine(device="cpu")
        self.engine.set_seed(42)

    def test_entropy_scale(self):
        """Entropy runs from 0 (constant) to 8 bits (uniform), on both scan paths."""
        self.engine.set_seed(0)
        result = self.scanner.scan_tensors({
            "constant": torch.ones(500),
            "small_values": torch.randn(300, 300) * 0.02,
            "uniform": torch.rand(300, 300),
            "chunked": torch.randn(1100, 1000) * 0.02,
        })
        entropy = {name: info.entropy for name, info in result.tensors.items()}

        assert entropy["constant"] == 0
        assert 6 < entropy["small_values"] < 8
        assert 7.9 < entropy["uniform"] <= 8
        assert 6 < entropy["chunked"] < 8
        assert not any(p.startswith("small_values") for p in result.suspicious_patterns)

    def test_scan_basic(self):
        specs = [
            TensorSpec("w1", (100, 100), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
            TensorSpec("b1", (100,), DType.FP32, InitMethod.ZEROS, seed=43),
        ]
        tensors = self.engine.create_tensors(specs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            result = self.scanner.scan_file(path)

            assert result.total_params == 10100
            assert len(result.tensors) == 2
            assert "w1" in result.tensors
            assert "b1" in result.tensors

    def test_scan_detects_duplicates(self):
        # Create two identical tensors
        specs = [
            TensorSpec("w1", (10, 10), DType.FP32, InitMethod.ZEROS, seed=42),
            TensorSpec("w2", (10, 10), DType.FP32, InitMethod.ZEROS, seed=42),  # Same seed = same values
        ]
        tensors = self.engine.create_tensors(specs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            result = self.scanner.scan_file(path)

            assert len(result.duplicate_tensors) == 1
            assert result.duplicate_tensors[0] == ("w1", "w2")

    def test_scan_detects_constant_tensors(self):
        specs = [
            TensorSpec("zeros", (10, 10), DType.FP32, InitMethod.ZEROS),
            TensorSpec("ones", (10, 10), DType.FP32, InitMethod.ONES),
            TensorSpec("random", (10, 10), DType.FP32, InitMethod.RANDOM, seed=42),
        ]
        tensors = self.engine.create_tensors(specs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            result = self.scanner.scan_file(path)

            # zeros and ones should be flagged as constant (std=0)
            assert any("Zero standard deviation" in p for p in result.suspicious_patterns)

    def test_compare_weights(self):
        specs1 = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        specs2 = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43)]

        tensors1 = self.engine.create_tensors(specs1)
        tensors2 = self.engine.create_tensors(specs2)

        with tempfile.TemporaryDirectory() as tmpdir:
            path1 = os.path.join(tmpdir, "test1.safetensors")
            path2 = os.path.join(tmpdir, "test2.safetensors")
            self.engine.save_safetensors(path1, tensors1)
            self.engine.save_safetensors(path2, tensors2)

            diff = self.scanner.compare_weights(path1, path2)

            assert "w1" in diff["common_keys"]
            assert diff["differences"]["w1"]["mean_abs_diff"] > 0
            assert diff["differences"]["w1"]["cosine_sim"] < 1.0


class TestIntegrityChecker:
    """Tests for IntegrityChecker."""

    def setup_method(self):
        self.checker = IntegrityChecker(device="cpu")
        self.engine = TensorEngine(device="cpu")
        self.engine.set_seed(42)

    def test_check_valid_file(self):
        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = self.engine.create_tensors(specs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            results = self.checker.check_file(path)
            summary = self.checker.summary()

            assert summary["failed"] == 0
            assert any(r.check_name == "file_hash" for r in results)
            assert any(r.check_name == "nan_inf_check" for r in results)

    def test_check_detects_nan(self):
        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = self.engine.create_tensors(specs)
        tensors["w1"][0, 0] = float('nan')

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            results = self.checker.check_file(path)
            summary = self.checker.summary()

            assert summary["failed"] == 1
            nan_check = [r for r in results if r.check_name == "nan_inf_check"][0]
            assert nan_check.status == CheckStatus.FAIL

    def test_check_detects_inf(self):
        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = self.engine.create_tensors(specs)
        tensors["w1"][0, 0] = float('inf')

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            results = self.checker.check_file(path)
            summary = self.checker.summary()

            assert summary["failed"] == 1

    def test_hash_verification(self):
        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = self.engine.create_tensors(specs)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.safetensors")
            self.engine.save_safetensors(path, tensors)

            # Get actual hash
            results = self.checker.check_file(path)
            hash_result = [r for r in results if r.check_name == "file_hash"][0]
            actual_hash = hash_result.details["sha256"]

            # Verify with correct hash
            results2 = self.checker.check_file(path, expected_hash=actual_hash)
            assert results2[0].status == CheckStatus.PASS

            # Verify with wrong hash
            results3 = self.checker.check_file(path, expected_hash="wrong_hash")
            assert results3[0].status == CheckStatus.FAIL


class TestModelBuilder:
    """Tests for ModelBuilder."""

    def setup_method(self):
        self.builder = ModelBuilder(device="cpu")
        self.engine = TensorEngine(device="cpu")
        self.engine.set_seed(42)

    def test_build_transformer_spec(self):
        spec = create_transformer_spec(
            vocab_size=1000,
            hidden_size=256,
            num_layers=2,
            num_heads=4,
            intermediate_size=1024,
            max_seq_len=512
        )

        assert spec.name == "transformer_lm"
        assert spec.architecture == "transformer"
        assert len(spec.layers) > 0
        assert spec.config["vocab_size"] == 1000
        assert spec.config["hidden_size"] == 256

    def test_build_model_from_spec(self):
        spec = create_transformer_spec(
            vocab_size=1000,
            hidden_size=256,
            num_layers=2,
            num_heads=4,
            intermediate_size=1024,
            max_seq_len=512
        )

        model = self.builder.build_from_spec(spec)

        assert model is not None
        info = self.builder.get_model_info()
        assert info["total_parameters"] > 0
        assert info["trainable_parameters"] > 0

    def test_load_weights(self):
        spec = create_transformer_spec(
            vocab_size=1000,
            hidden_size=256,
            num_layers=1,
            num_heads=4,
            intermediate_size=1024,
            max_seq_len=512
        )
        model = self.builder.build_from_spec(spec)

        # Generate matching weights with appropriate init per shape
        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        weight_specs = []
        for i, (name, param) in enumerate(model.named_parameters()):
            if param.dim() == 1:
                # Biases and LayerNorm params - use zeros or ones
                if "bias" in name:
                    init_method = InitMethod.ZEROS
                else:
                    init_method = InitMethod.ONES  # LayerNorm weight
            else:
                init_method = InitMethod.XAVIER_UNIFORM

            weight_specs.append(TensorSpec(
                name=name,
                shape=tuple(param.shape),
                dtype=DType.FP32,
                init_method=init_method,
                seed=42 + i
            ))

        tensors = engine.create_tensors(weight_specs)
        result = self.builder.load_weights(tensors, strict=False)

        assert result["loaded_count"] > 0
        assert len(result["shape_mismatches"]) == 0

    def test_detect_missing_tensors(self):
        expected = [
            {"name": "w1", "shape": (10, 10)},
            {"name": "w2", "shape": (10, 10)},
            {"name": "w3", "shape": (10, 10)},
        ]
        weights = {
            "w1": torch.randn(10, 10),
            "w2": torch.randn(10, 10),
        }

        missing = self.builder.detect_missing_tensors(expected, weights)
        assert missing == ["w3"]

    def test_detect_corrupted_tensors(self):
        weights = {
            "good": torch.randn(10, 10),
            "nan": torch.full((10, 10), float('nan')),
            "inf": torch.full((10, 10), float('inf')),
            "empty": torch.empty(0),
        }

        corrupted = self.builder.detect_corrupted_tensors(weights)
        assert "nan" in corrupted
        assert "inf" in corrupted
        assert "empty" in corrupted
        assert "good" not in corrupted

    def test_save_load_model(self):
        spec = create_transformer_spec(
            vocab_size=1000,
            hidden_size=256,
            num_layers=1,
            num_heads=4,
            intermediate_size=1024,
            max_seq_len=512
        )
        model = self.builder.build_from_spec(spec)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            self.builder.save_model(path)

            # Create new builder and load
            builder2 = ModelBuilder(device="cpu")
            builder2.load_model(path)

            assert builder2.model is not None
            assert builder2.spec is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
