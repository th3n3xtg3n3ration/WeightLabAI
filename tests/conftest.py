#!/usr/bin/env python3
"""
Pytest configuration and fixtures for WeightLab AI tests.
"""
import os
import tempfile

import pytest
import torch


@pytest.fixture(scope="session")
def device():
    """Default device for tests."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def temp_dir():
    """Temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture(scope="function")
def tensor_engine(device):
    """TensorEngine instance."""
    from weightlab import TensorEngine
    engine = TensorEngine(device=device)
    engine.set_seed(42)
    return engine


@pytest.fixture(scope="function")
def weight_scanner(device):
    """WeightScanner instance."""
    from weightlab import WeightScanner
    return WeightScanner(device=device)


@pytest.fixture(scope="function")
def integrity_checker(device):
    """IntegrityChecker instance."""
    from weightlab import IntegrityChecker
    return IntegrityChecker(device=device)


@pytest.fixture(scope="function")
def model_builder(device):
    """ModelBuilder instance."""
    from weightlab import ModelBuilder
    return ModelBuilder(device=device)


@pytest.fixture(scope="function")
def small_model_config():
    """Small model configuration for testing."""
    return {
        "vocab_size": 1000,
        "hidden_size": 256,
        "num_layers": 2,
        "num_heads": 4,
        "intermediate_size": 1024,
        "max_seq_len": 512
    }


@pytest.fixture(scope="function")
def sample_tensors(tensor_engine):
    """Generate sample tensors for testing."""
    from weightlab import DType, InitMethod, TensorSpec

    specs = [
        TensorSpec("embedding.weight", (1000, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=42),
        TensorSpec("layer_0.attention.q_proj.weight", (256, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=43),
        TensorSpec("layer_0.attention.k_proj.weight", (256, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=44),
        TensorSpec("layer_0.attention.v_proj.weight", (256, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=45),
        TensorSpec("layer_0.attention.out_proj.weight", (256, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=46),
        TensorSpec("layer_0.ln1.weight", (256,), DType.FP32, InitMethod.ONES, seed=47),
        TensorSpec("layer_0.ln1.bias", (256,), DType.FP32, InitMethod.ZEROS, seed=48),
        TensorSpec("lm_head.weight", (1000, 256), DType.FP32, InitMethod.XAVIER_UNIFORM, seed=49),
    ]

    return tensor_engine.create_tensors(specs)


@pytest.fixture(scope="function")
def sample_safetensors_file(tensor_engine, sample_tensors, temp_dir):
    """Create a sample safetensors file."""
    path = os.path.join(temp_dir, "sample_weights.safetensors")
    tensor_engine.save_safetensors(path, sample_tensors)
    return path


# Pytest configuration
def pytest_configure(config):
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "gpu: marks tests as requiring GPU")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")


def pytest_collection_modifyitems(config, items):
    """Skip GPU tests if no CUDA."""
    if not torch.cuda.is_available():
        skip_gpu = pytest.mark.skip(reason="CUDA not available")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)
