#!/usr/bin/env python3
"""
Tests for tokenizer_trainer.py - Tokenizer training.
"""
import os
import tempfile

import pytest

# Optional dependencies - skip if not available
pytest.importorskip("transformers", reason="transformers not installed")

from weightlab.tokenizer_trainer import TokenizerTrainer


class TestTokenizerTrainer:
    """Tests for TokenizerTrainer."""

    def setup_method(self):
        self.trainer = TokenizerTrainer(output_dir="./test_tokenizer_output")

    def teardown_method(self):
        import shutil
        if os.path.exists("./test_tokenizer_output"):
            shutil.rmtree("./test_tokenizer_output")

    def test_train_bpe(self):
        """Test BPE tokenizer training."""
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_file = os.path.join(tmpdir, "corpus.txt")
            with open(corpus_file, "w") as f:
                for i in range(100):
                    f.write(f"This is sentence number {i} with some unique words like word{i} and token{i}.\n")
                f.write("Hello world\n" * 50)

            tokenizer = self.trainer.train_bpe(
                corpus_files=[corpus_file],
                vocab_size=500,
                min_frequency=1
            )

            assert tokenizer is not None
            assert tokenizer.get_vocab_size() > 100

    def test_train_wordpiece(self):
        """Test WordPiece tokenizer training."""
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_file = os.path.join(tmpdir, "corpus.txt")
            with open(corpus_file, "w") as f:
                f.write("Hello world\n" * 100)

            tokenizer = self.trainer.train_wordpiece(
                corpus_files=[corpus_file],
                vocab_size=300,
                min_frequency=1
            )

            assert tokenizer is not None

    def test_train_unigram(self):
        """Test Unigram tokenizer training."""
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_file = os.path.join(tmpdir, "corpus.txt")
            with open(corpus_file, "w") as f:
                f.write("Hello world\n" * 100)

            tokenizer = self.trainer.train_unigram(
                corpus_files=[corpus_file],
                vocab_size=300
            )

            assert tokenizer is not None

    def test_evaluate_tokenizer(self):
        """Test tokenizer evaluation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_file = os.path.join(tmpdir, "corpus.txt")
            with open(corpus_file, "w") as f:
                f.write("Hello world\n" * 100)

            self.trainer.train_bpe([corpus_file], vocab_size=300)
            hf_tokenizer = self.trainer.to_hf_tokenizer("test_bpe")

            metrics = self.trainer.evaluate_tokenizer(["Hello world", "Test text"])

            assert "vocab_size" in metrics
            assert "compression_ratio" in metrics
            assert "unk_rate" in metrics
            assert metrics["vocab_size"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
