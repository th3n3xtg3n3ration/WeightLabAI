#!/usr/bin/env python3
"""
Tests for cli.py - Command line interface.
"""
import os
import sys
import tempfile
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest

from weightlab.cli import (
    cmd_build,
    cmd_check,
    cmd_compare,
    cmd_generate,
    cmd_scan,
    main,
)


class TestCLI:
    """Tests for CLI commands."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_generate_command(self):
        """Test generate command."""
        output = os.path.join(self.temp_dir.name, "weights.safetensors")

        # Mock args
        args = MagicMock()
        args.output = output
        args.specs = [
            "w1:10,10:FP32:XAVIER_UNIFORM",
            "b1:10:FP32:ZEROS"
        ]
        args.seed = 42
        args.device = "cpu"

        cmd_generate(args)

        # Verify file created
        assert os.path.exists(output)

        # Verify content
        from weightlab.tensor_engine import TensorEngine
        engine = TensorEngine(device="cpu")
        tensors = engine.load_safetensors(output)
        assert "w1" in tensors
        assert "b1" in tensors
        assert tensors["w1"].shape == (10, 10)
        assert tensors["b1"].shape == (10,)

    def test_scan_command(self):
        """Test scan command."""
        from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec

        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        specs = [
            TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
            TensorSpec("b1", (10,), DType.FP32, InitMethod.ZEROS, seed=43),
        ]
        tensors = engine.create_tensors(specs)

        filepath = os.path.join(self.temp_dir.name, "test.safetensors")
        engine.save_safetensors(filepath, tensors)

        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.file = filepath
            args.verbose = True
            args.device = "cpu"

            cmd_scan(args)
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "Total params" in output
        assert "w1" in output
        assert "b1" in output

    def test_compare_command(self):
        """Test compare command."""
        from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec

        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        specs1 = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        specs2 = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43)]

        tensors1 = engine.create_tensors(specs1)
        tensors2 = engine.create_tensors(specs2)

        filepath1 = os.path.join(self.temp_dir.name, "test1.safetensors")
        filepath2 = os.path.join(self.temp_dir.name, "test2.safetensors")

        engine.save_safetensors(filepath1, tensors1)
        engine.save_safetensors(filepath2, tensors2)

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.file1 = filepath1
            args.file2 = filepath2
            args.device = "cpu"

            cmd_compare(args)
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "Common keys" in output
        assert "w1" in output

    def test_check_command(self):
        """Test check command."""
        from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec

        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = engine.create_tensors(specs)

        filepath = os.path.join(self.temp_dir.name, "test.safetensors")
        engine.save_safetensors(filepath, tensors)

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.file = filepath
            args.expected_hash = None
            args.json = True
            args.device = "cpu"

            with patch('sys.exit') as mock_exit:
                cmd_check(args)
                mock_exit.assert_called_once()
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "PASS" in output
        assert "file_hash" in output

    def test_check_command_with_hash(self):
        """Test check command with expected hash."""
        import hashlib

        from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec

        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = engine.create_tensors(specs)

        filepath = os.path.join(self.temp_dir.name, "test.safetensors")
        engine.save_safetensors(filepath, tensors)

        # Get actual hash
        with open(filepath, "rb") as f:
            actual_hash = hashlib.sha256(f.read()).hexdigest()

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.file = filepath
            args.expected_hash = actual_hash
            args.json = True
            args.device = "cpu"

            with patch('sys.exit') as mock_exit:
                cmd_check(args)
                mock_exit.assert_called_once()
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "PASS" in output
        assert "matches" in output

    def test_check_command_wrong_hash(self):
        """Test check command with wrong hash."""
        from weightlab.tensor_engine import DType, InitMethod, TensorEngine, TensorSpec

        engine = TensorEngine(device="cpu")
        engine.set_seed(42)

        specs = [TensorSpec("w1", (10, 10), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42)]
        tensors = engine.create_tensors(specs)

        filepath = os.path.join(self.temp_dir.name, "test.safetensors")
        engine.save_safetensors(filepath, tensors)

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.file = filepath
            args.expected_hash = "wrong_hash"
            args.json = True
            args.device = "cpu"

            with patch('sys.exit') as mock_exit:
                cmd_check(args)
                mock_exit.assert_called_once()
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "FAIL" in output or "mismatch" in output.lower()

    def test_build_command(self):
        """Test build command."""
        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            args = MagicMock()
            args.arch = "transformer"
            args.vocab_size = 1000
            args.hidden_size = 256
            args.num_layers = 2
            args.num_heads = 4
            args.intermediate_size = 1024
            args.max_seq_len = 512
            args.device = "cpu"

            cmd_build(args)
        finally:
            sys.stdout = old_stdout

        output = captured.getvalue()
        assert "params" in output.lower()

    def test_merge_parser(self):
        """Test merge argument parsing."""
        with patch('sys.argv', ['weightlab', 'merge', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_quantize_parser(self):
        """Test quantize argument parsing."""
        with patch('sys.argv', ['weightlab', 'quantize', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_eval_parser(self):
        """Test eval argument parsing."""
        with patch('sys.argv', ['weightlab', 'eval', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_train_parser(self):
        """Test train argument parsing."""
        with patch('sys.argv', ['weightlab', 'train', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_eval_api_provider_args(self):
        """Test eval parser accepts closed-API provider flags."""
        with patch('sys.argv', ['weightlab', 'eval', '--model', 'gpt-4o', '--api-provider', 'openai', '--api-key', 'test-key']), \
             patch('weightlab.cli.cmd_eval') as mock_cmd:
            main()
            mock_cmd.assert_called_once()
            args = mock_cmd.call_args[0][0]
            assert args.api_provider == 'openai'
            assert args.api_key == 'test-key'

    def test_train_extended_model_types(self):
        """Test train parser accepts bert, t5, mistral, qwen2, gemma."""
        for model_type in ['bert', 'roberta', 't5', 'mistral', 'qwen2', 'gemma']:
            with patch('sys.argv', ['weightlab', 'train', '--mode', 'pretrain', '--model-type', model_type]), \
                 patch('weightlab.cli.cmd_train') as mock_cmd:
                main()
                mock_cmd.assert_called_once()
                assert mock_cmd.call_args[0][0].model_type == model_type


class TestCLIArgumentParsing:
    """Tests for argument parsing."""

    def test_generate_parser(self):
        from weightlab.cli import main

        with patch('sys.argv', ['weightlab', 'generate', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_scan_parser(self):
        with patch('sys.argv', ['weightlab', 'scan', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_compare_parser(self):
        with patch('sys.argv', ['weightlab', 'compare', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_check_parser(self):
        with patch('sys.argv', ['weightlab', 'check', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0

    def test_build_parser(self):
        with patch('sys.argv', ['weightlab', 'build', '--help']):
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
