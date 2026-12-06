#!/usr/bin/env python3
"""
Tests for quantization.py - Pure PyTorch tensor operations.
"""
import tempfile

import pytest
import torch
import torch.nn as nn

# Optional dependencies - skip if not available
pytest.importorskip("transformers", reason="transformers not installed")

from weightlab.quantization import (
    QuantConfig,
    QuantizationResearcher,
    rtn_quantize,
    smoothquant_quantize,
)


class SimpleLinearModel(nn.Module):
    """Simple model for testing quantization without transformers."""
    def __init__(self, vocab_size=1000, hidden_size=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 4)
        self.linear2 = nn.Linear(hidden_size * 4, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return self.output(x)


class TestRTNQuantize:
    """Tests for RTN quantization (pure PyTorch)."""

    def setup_method(self):
        self.model = SimpleLinearModel(vocab_size=100, hidden_size=64)
        self.temp_dir = tempfile.TemporaryDirectory()

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_rtn_quantize_4bit(self):
        """Test 4-bit RTN quantization."""
        quantized = rtn_quantize(self.model, bits=4, group_size=32, sym=True)

        # Check that linear layers were replaced
        for name, module in quantized.named_modules():
            if isinstance(module, nn.Linear):
                # Should be replaced with QuantizedLinear
                assert hasattr(module, 'weight')
                assert module.weight.dtype == torch.int8 or module.weight.dtype == torch.uint8

    def test_rtn_quantize_8bit(self):
        """Test 8-bit RTN quantization."""
        quantized = rtn_quantize(self.model, bits=8, group_size=32, sym=True)

        # Check forward pass works
        with torch.no_grad():
            input_ids = torch.randint(0, 100, (1, 10))
            output = quantized(input_ids)
            assert output.shape == (1, 10, 100)

    def test_rtn_quantize_asymmetric(self):
        """Test asymmetric RTN quantization."""
        quantized = rtn_quantize(self.model, bits=4, group_size=32, sym=False)

        with torch.no_grad():
            input_ids = torch.randint(0, 100, (1, 10))
            output = quantized(input_ids)
            assert output.shape == (1, 10, 100)


class TestSmoothQuant:
    """Tests for SmoothQuant quantization."""

    def setup_method(self):
        self.model = SimpleLinearModel(vocab_size=100, hidden_size=64)

    def test_smoothquant_returns_model(self):
        """Test that smoothquant_quantize returns the model."""
        result = smoothquant_quantize(self.model, bits=8, alpha=0.5, num_calibration_samples=2)
        assert result is self.model

    def test_smoothquant_forward_pass(self):
        """Test that quantized model can run forward pass."""
        smoothquant_quantize(self.model, bits=8, alpha=0.5, num_calibration_samples=2)

        with torch.no_grad():
            input_ids = torch.randint(0, 100, (1, 10))
            output = self.model(input_ids)
            assert output.shape == (1, 10, 100)
            assert not torch.isnan(output).any()


class TestQuantConfig:
    """Tests for QuantConfig dataclass."""

    def test_default_config(self):
        config = QuantConfig()
        assert config.method == "gptq"
        assert config.bits == 4
        assert config.group_size == 128
        assert config.sym == True
        assert config.dtype == "float16"

    def test_custom_config(self):
        config = QuantConfig(
            method="rtn",
            bits=8,
            group_size=64,
            sym=False,
            dtype="float32",
            device="cpu",
            output_dir="./test_quant"
        )
        assert config.method == "rtn"
        assert config.bits == 8
        assert config.group_size == 64
        assert config.sym == False
        assert config.dtype == "float32"


class TestQuantizationResearcher:
    """Tests for QuantizationResearcher (requires transformers)."""

    def test_config_creation(self):
        config = QuantConfig(method="rtn", bits=4, device="cpu")
        researcher = QuantizationResearcher(config)
        assert researcher.config.method == "rtn"
        assert researcher.config.bits == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
