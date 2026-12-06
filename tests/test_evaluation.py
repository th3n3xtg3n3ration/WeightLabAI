#!/usr/bin/env python3
"""
Tests for evaluation.py - Evaluation metrics.
"""

import pytest
import torch.nn as nn

# Optional dependencies - skip if not available
pytest.importorskip("transformers", reason="transformers not installed")

from unittest.mock import MagicMock, patch
import json

from weightlab.evaluation import APIClient, EvalConfig, EvaluationHarness


class SimpleLM(nn.Module):
    """Simple language model for testing."""
    def __init__(self, vocab_size=1000, hidden_size=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x, _ = self.lstm(x)
        return self.output(x)


class TestEvalConfig:
    """Tests for EvalConfig."""

    def test_default_config(self):
        config = EvalConfig(model_path="./test_model")
        assert config.model_path == "./test_model"
        # Default tasks is None, gets set in load_model
        assert config.tasks is None or config.tasks == ["perplexity", "mmlu", "gsm8k", "humaneval", "truthfulqa"]
        assert config.device == "cuda"  # or cpu if no cuda
        assert config.dtype == "float16"

    def test_custom_config(self):
        config = EvalConfig(
            model_path="./test_model",
            tasks=["perplexity", "mmlu"],
            device="cpu",
            dtype="float32",
            limit=10,
            output_dir="./test_output"
        )
        assert config.tasks == ["perplexity", "mmlu"]
        assert config.limit == 10


class TestEvaluationHarness:
    """Tests for EvaluationHarness (requires transformers)."""

    def test_harness_creation(self):
        config = EvalConfig(model_path="./test_model", device="cpu")
        harness = EvaluationHarness(config)
        assert harness.config == config
        assert harness.results == {}

    def test_api_client_providers(self):
        """Test APIClient text extraction and mocked HTTP requests for OpenAI, Anthropic, Gemini."""
        responses = {
            "openai": {"choices": [{"message": {"content": "42"}}]},
            "anthropic": {"content": [{"text": "42"}]},
            "gemini": {"candidates": [{"content": {"parts": [{"text": "42"}]}}]},
        }
        for provider, payload in responses.items():
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp

            client = APIClient(provider=provider, model="test-model", api_key="test-key")
            with patch("urllib.request.urlopen", return_value=mock_resp):
                assert client.generate("2+2?") == "42"

    def test_api_harness_perplexity_rejected(self):
        """Perplexity requires local logits and should raise ValueError for closed APIs."""
        config = EvalConfig(
            model_path="claude-3-5-sonnet",
            api_provider="anthropic",
            api_key="test-key",
            device="cpu",
        )
        harness = EvaluationHarness(config)
        harness.load_model()
        assert harness.api_client is not None
        with pytest.raises(ValueError, match="local model"):
            harness.evaluate_perplexity()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
