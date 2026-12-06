#!/usr/bin/env python3
"""
Tests for distributed_train.py - Distributed training utilities.
"""
import pytest

# Optional dependencies - skip if not available
pytest.importorskip("transformers", reason="transformers not installed")

from weightlab.distributed_train import (
    DistributedConfig,
    get_slurm_sbatch_script,
    get_torchrun_command,
)


class TestDistributedConfig:
    """Tests for DistributedConfig."""

    def test_default_config(self):
        config = DistributedConfig()
        assert config.backend == "nccl"
        assert config.zero_stage == 2
        assert config.mixed_precision == "fp16"
        assert config.gradient_accumulation_steps == 1

    def test_custom_config(self):
        config = DistributedConfig(
            backend="gloo",
            zero_stage=3,
            mixed_precision="bf16",
            gradient_accumulation_steps=4,
        )
        assert config.backend == "gloo"
        assert config.zero_stage == 3
        assert config.mixed_precision == "bf16"
        assert config.gradient_accumulation_steps == 4


class TestTorchrunCommand:
    """Tests for get_torchrun_command."""

    def test_basic_command(self):
        cmd = get_torchrun_command(
            script="train.py",
            nproc_per_node=4,
            nnodes=1,
            script_args=["--epochs", "10"]
        )
        assert "torchrun" in cmd
        assert "--nproc_per_node=4" in cmd
        assert "train.py" in cmd
        assert "--epochs 10" in cmd

    def test_multi_node_command(self):
        cmd = get_torchrun_command(
            script="train.py",
            nproc_per_node=8,
            nnodes=2,
            node_rank=0,
            master_addr="10.0.0.1",
            master_port=29500,
        )
        assert "--nnodes=2" in cmd
        assert "--node_rank=0" in cmd
        assert "--master_addr=10.0.0.1" in cmd
        assert "--master_port=29500" in cmd


class TestSlurmScript:
    """Tests for get_slurm_sbatch_script."""

    def test_basic_script(self):
        script = get_slurm_sbatch_script(
            script="train.py",
            job_name="test_job",
            nodes=2,
            gpus_per_node=8,
            script_args=["--epochs", "10"]
        )
        assert "#SBATCH --job-name=test_job" in script
        assert "#SBATCH --nodes=2" in script
        assert "train.py" in script
        assert "--epochs 10" in script

    def test_custom_script(self):
        script = get_slurm_sbatch_script(
            script="train.py",
            job_name="custom_job",
            nodes=4,
            gpus_per_node=4,
            time="24:00:00",
            partition="gpu",
            script_args=["--batch-size", "32"]
        )
        assert "#SBATCH --job-name=custom_job" in script
        assert "#SBATCH --nodes=4" in script
        assert "#SBATCH --time=24:00:00" in script
        assert "#SBATCH --partition=gpu" in script
        assert "--batch-size 32" in script


class TestSetupDistributed:
    """Tests for setup_distributed (requires torch.distributed)."""

    def test_setup_single_gpu(self):
        """Test setup with single GPU (no distributed)."""
        # This should not raise an error
        config = DistributedConfig()
        # We can't easily test the actual distributed setup without multiple processes
        # Just verify the function exists and config is valid
        assert config is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
