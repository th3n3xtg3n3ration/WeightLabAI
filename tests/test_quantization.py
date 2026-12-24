#!/usr/bin/env python3
"""
Tests for quantization.py - Pure PyTorch tensor operations.
"""
import copy
import tempfile
import warnings
from unittest.mock import MagicMock, patch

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
        assert not any(isinstance(m, nn.Linear) for m in quantized.modules())
        assert quantized.linear1.weight.dtype == torch.int8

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


def relative_error(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=50, n_embd=32, n_layer=1, n_head=2, n_positions=16,
        bos_token_id=0, eos_token_id=0,
    )
    return GPT2LMHeadModel(config).eval()


class TestQuantizationAccuracy:
    """Quantized layers must stay close to the original ones."""

    @pytest.mark.parametrize("sym", [True, False])
    @pytest.mark.parametrize("in_features", [64, 50, 10])  # full, partial and single short group
    def test_rtn_output(self, sym, in_features):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(in_features, 32))
        model[0].bias.data.fill_(3.0)
        x = torch.randn(8, in_features)
        expected = model(x)
        assert relative_error(rtn_quantize(model, 8, 32, sym)(x), expected) < 0.02

    @pytest.mark.parametrize("sym", [True, False])
    @pytest.mark.parametrize("value", [0.0, 0.5, -0.5])
    def test_rtn_constant_weights(self, sym, value):
        model = nn.Sequential(nn.Linear(8, 4, bias=False))
        model[0].weight.data.fill_(value)
        weight = rtn_quantize(model, 4, 8, sym)[0].dequantized_weight()
        assert torch.allclose(weight, torch.full((4, 8), value), atol=1e-5)

    def test_more_bits_are_more_accurate(self):
        torch.manual_seed(0)
        layer = nn.Linear(64, 64)
        errors = [
            relative_error(
                rtn_quantize(nn.Sequential(copy.deepcopy(layer)), b)[0].dequantized_weight(),
                layer.weight,
            )
            for b in (2, 4, 8)
        ]
        assert errors[0] > errors[1] > errors[2]

    def test_smoothquant_output(self):
        torch.manual_seed(0)
        model = SimpleLinearModel(vocab_size=100, hidden_size=64)
        ids = torch.randint(0, 100, (2, 10))
        expected = model(ids)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # every layer must get activation statistics
            smoothquant_quantize(model, num_calibration_samples=4)
        assert relative_error(model(ids), expected) < 0.05

    def test_smoothing_helps_with_outlier_channels(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Embedding(100, 64), nn.Linear(64, 64))
        model[0].weight.data[:, 0] *= 100
        model[1].weight.data[:, 0] /= 100
        ids = torch.arange(100).view(1, -1)
        expected = model(ids)
        smoothed = smoothquant_quantize(copy.deepcopy(model), num_calibration_samples=8)
        with pytest.warns(UserWarning, match="without smoothing"):
            plain = smoothquant_quantize(copy.deepcopy(model), num_calibration_samples=0)
        assert relative_error(smoothed(ids), expected) < relative_error(plain(ids), expected) / 2

    @pytest.mark.parametrize("quantize", [rtn_quantize, smoothquant_quantize])
    def test_gpt2_layers_are_quantized(self, quantize):
        """GPT-2 uses Conv1D layers; its tied output head is left alone."""
        model = tiny_gpt2()
        ids = torch.arange(16).view(1, -1)
        expected = model(ids).logits
        quantized = quantize(copy.deepcopy(model), bits=8)
        assert not isinstance(quantized.transformer.h[0].attn.c_attn, type(model.transformer.h[0].attn.c_attn))
        assert quantized.lm_head.weight is quantized.transformer.wte.weight
        assert relative_error(quantized(ids).logits, expected) < 0.05

    @pytest.mark.parametrize("quantize", [rtn_quantize, smoothquant_quantize])
    def test_unsupported_bits_are_rejected(self, quantize):
        with pytest.raises(ValueError, match="bits"):
            quantize(nn.Sequential(nn.Linear(2, 2)), bits=16)


class TestResearcherWorkflow:
    """Quantize, measure, save and evaluate through QuantizationResearcher."""

    def make(self, tmp_path, **kwargs):
        options = {"method": "rtn", "device": "cpu", "dtype": "float32", **kwargs}
        researcher = QuantizationResearcher(QuantConfig(output_dir=str(tmp_path / "out"), **options))
        researcher.model = tiny_gpt2()
        researcher.model_path = "source-model"
        researcher.tokenizer = MagicMock()
        return researcher

    def test_baseline_is_kept_and_size_shrinks(self, tmp_path):
        researcher = self.make(tmp_path, bits=4, group_size=32)
        before = copy.deepcopy(researcher.model.state_dict())
        researcher.quantize()
        assert all(torch.equal(v, before[k]) for k, v in researcher.model.state_dict().items())
        assert researcher.measure_model_size()["compression_ratio"] > 1.5

    @pytest.mark.parametrize("method", ["rtn", "smoothquant"])
    def test_saved_model_can_be_loaded(self, tmp_path, method):
        from transformers import AutoModelForCausalLM

        researcher = self.make(tmp_path, method=method, bits=8)
        quantized = researcher.quantize()
        path = researcher.save_quantized()
        loaded = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        ids = torch.arange(16).view(1, -1)
        assert relative_error(loaded(ids).logits, quantized(ids).logits) < 0.05

    def test_evaluation_compares_quantized_with_baseline(self, tmp_path):
        researcher = self.make(tmp_path)
        seen = []

        def fake_perplexity(harness):
            seen.append(harness.model)
            harness.results["perplexity"] = {"perplexity": 10.0}

        with patch("weightlab.evaluation.EvaluationHarness.evaluate_perplexity", fake_perplexity):
            results = researcher.evaluate_quantization(["perplexity"])
        assert seen == [researcher.quantized_model, researcher.model]
        assert results["quantized"] and results["fp16"]
        assert (tmp_path / "out" / "quantization_results.json").exists()

    def test_gguf_script(self, tmp_path):
        researcher = self.make(tmp_path, method="gguf", bits=4)
        researcher.quantize()
        script = (tmp_path / "out" / "convert_gguf.sh").read_text()
        assert "convert_hf_to_gguf.py" in script and "Q4_K_M" in script
        with pytest.raises(ValueError, match="llama.cpp"):
            researcher.evaluate_quantization()

    def test_gptq_and_awq_calls(self, tmp_path):
        """Check the arguments passed to the optional backends, which are mocked here."""
        rows = MagicMock()
        rows.shuffle.return_value = [{"text": ""}, {"text": "one"}, {"text": "two"}]
        gptq, awq = MagicMock(), MagicMock()
        with patch.dict("sys.modules", {"auto_gptq": gptq, "awq": awq}), patch(
            "datasets.load_dataset", return_value=rows
        ):
            self.make(tmp_path, method="gptq", gptq_samples=2).quantize()
            self.make(tmp_path, method="awq", awq_samples=2).quantize()
        gptq_load = gptq.AutoGPTQForCausalLM.from_pretrained
        awq_load = awq.AutoAWQForCausalLM.from_pretrained
        assert gptq_load.call_args.args == awq_load.call_args.args == ("source-model",)
        assert len(gptq_load.return_value.quantize.call_args.args[0]) == 2
        assert awq_load.return_value.quantize.call_args.kwargs["calib_data"] == ["one", "two"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
