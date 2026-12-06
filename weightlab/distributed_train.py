#!/usr/bin/env python3
"""
Distributed Training Utilities for WeightLab
Supports multi-GPU, multi-node training with DeepSpeed/FSDP/Accelerate
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import TrainingArguments


@dataclass
class DistributedConfig:
    """Configuration for distributed training."""
    # Backend
    backend: str = "nccl"  # nccl, gloo, mpi

    # DeepSpeed
    use_deepspeed: bool = False
    deepspeed_config: Optional[str] = None
    zero_stage: int = 2  # 0, 1, 2, 3
    offload_optimizer: bool = False
    offload_param: bool = False

    # FSDP (FairScale/PyTorch)
    use_fsdp: bool = False
    fsdp_sharding_strategy: str = "FULL_SHARD"  # FULL_SHARD, SHARD_GRAD_OP, NO_SHARD
    fsdp_cpu_offload: bool = False
    fsdp_activation_checkpointing: bool = True

    # Accelerate
    use_accelerate: bool = False
    mixed_precision: str = "fp16"  # fp16, bf16, no

    # General
    gradient_accumulation_steps: int = 1
    gradient_clipping: float = 1.0
    dataloader_num_workers: int = 4
    pin_memory: bool = True

    # Communication
    timeout_minutes: int = 30
    find_unused_parameters: bool = False


def setup_distributed(config: DistributedConfig) -> Dict[str, Any]:
    """Initialize distributed training environment."""

    # Get rank info from environment (set by torchrun/slurm)
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    is_distributed = world_size > 1

    if is_distributed:
        # Initialize process group
        dist.init_process_group(
            backend=config.backend,
            init_method="env://",
            timeout=torch.distributed.default_pg_timeout
        )

        # Set device
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return {
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "is_distributed": is_distributed,
        "device": device,
        "is_main_process": rank == 0
    }


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def create_distributed_dataloader(
    dataset,
    batch_size: int,
    config: DistributedConfig,
    distributed_info: Dict,
    shuffle: bool = True,
    collate_fn=None
) -> DataLoader:
    """Create DataLoader with DistributedSampler."""

    if distributed_info["is_distributed"]:
        sampler = DistributedSampler(
            dataset,
            num_replicas=distributed_info["world_size"],
            rank=distributed_info["rank"],
            shuffle=shuffle
        )
        shuffle = False  # Sampler handles shuffling
    else:
        sampler = None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=config.dataloader_num_workers,
        pin_memory=config.pin_memory,
        collate_fn=collate_fn,
        drop_last=True
    )


def wrap_model_ddp(model, config: DistributedConfig, distributed_info: Dict):
    """Wrap model with DistributedDataParallel."""

    if not distributed_info["is_distributed"]:
        return model.to(distributed_info["device"])

    model = model.to(distributed_info["device"])

    return DDP(
        model,
        device_ids=[distributed_info["local_rank"]],
        output_device=distributed_info["local_rank"],
        find_unused_parameters=config.find_unused_parameters,
        gradient_as_bucket_view=True
    )


def create_deepspeed_config(config: DistributedConfig, output_dir: str) -> Dict:
    """Generate DeepSpeed JSON config."""

    ds_config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "gradient_clipping": config.gradient_clipping,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "weight_decay": "auto"
            }
        },
        "scheduler": {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": "auto",
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto"
            }
        },
        "fp16": {
            "enabled": config.mixed_precision == "fp16",
            "loss_scale": 0,
            "initial_scale_power": 16
        },
        "bf16": {
            "enabled": config.mixed_precision == "bf16"
        },
        "zero_optimization": {
            "stage": config.zero_stage,
            "offload_optimizer": {
                "device": "cpu" if config.offload_optimizer else "none"
            },
            "offload_param": {
                "device": "cpu" if config.offload_param else "none"
            },
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": "auto",
            "stage3_prefetch_bucket_size": "auto",
            "stage3_param_persistence_threshold": "auto"
        },
        "activation_checkpointing": {
            "partition_activations": True,
            "cpu_checkpointing": config.fsdp_cpu_offload,
            "contiguous_memory_optimization": True
        },
        "wall_clock_breakdown": False,
        "logging": {
            "steps_per_print": 100
        }
    }

    # Save config
    config_path = Path(output_dir) / "deepspeed_config.json"
    with open(config_path, "w") as f:
        json.dump(ds_config, f, indent=2)

    return ds_config


def get_training_arguments(config: DistributedConfig, distributed_info: Dict, **kwargs) -> TrainingArguments:
    """Create TrainingArguments with distributed settings."""

    args = TrainingArguments(
        output_dir=kwargs.get("output_dir", "./output"),
        per_device_train_batch_size=kwargs.get("batch_size", 4),
        per_device_eval_batch_size=kwargs.get("eval_batch_size", 4),
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=kwargs.get("learning_rate", 5e-5),
        weight_decay=kwargs.get("weight_decay", 0.01),
        warmup_steps=kwargs.get("warmup_steps", 100),
        max_steps=kwargs.get("max_steps", 1000),
        num_train_epochs=kwargs.get("num_epochs"),
        logging_steps=kwargs.get("logging_steps", 10),
        save_steps=kwargs.get("save_steps", 500),
        eval_steps=kwargs.get("eval_steps", 500),
        evaluation_strategy=kwargs.get("eval_strategy", "steps"),
        save_total_limit=kwargs.get("save_limit", 3),
        load_best_model_at_end=kwargs.get("load_best", True),
        metric_for_best_model=kwargs.get("metric", "eval_loss"),
        greater_is_better=False,
        fp16=config.mixed_precision == "fp16",
        bf16=config.mixed_precision == "bf16",
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=config.pin_memory,
        remove_unused_columns=False,
        label_names=kwargs.get("label_names", ["labels"]),
        report_to=kwargs.get("report_to", "tensorboard"),
        ddp_find_unused_parameters=config.find_unused_parameters,
        ddp_timeout=config.timeout_minutes * 60,
        deepspeed=config.deepspeed_config if config.use_deepspeed else None,
        fsdp=kwargs.get("fsdp_config") if config.use_fsdp else None,
        **{k: v for k, v in kwargs.items() if k not in [
            "output_dir", "batch_size", "eval_batch_size", "learning_rate",
            "weight_decay", "warmup_steps", "max_steps", "num_epochs",
            "logging_steps", "save_steps", "eval_steps", "eval_strategy",
            "save_limit", "load_best", "metric", "label_names", "report_to",
            "fsdp_config"
        ]}
    )

    return args


def print_distributed_info(distributed_info: Dict):
    """Print distributed training info (rank 0 only)."""
    if distributed_info["is_main_process"]:
        print("=" * 50)
        print("DISTRIBUTED TRAINING INFO")
        print("=" * 50)
        print(f"World Size: {distributed_info['world_size']}")
        print(f"Rank: {distributed_info['rank']}")
        print(f"Local Rank: {distributed_info['local_rank']}")
        print(f"Device: {distributed_info['device']}")
        print(f"Backend: {os.environ.get('NCCL_BACKEND', 'nccl')}")
        print("=" * 50)


# Launch helpers
def get_torchrun_command(
    script: str,
    nproc_per_node: int = 8,
    nnodes: int = 1,
    node_rank: int = 0,
    master_addr: str = "localhost",
    master_port: int = 29500,
    script_args: List[str] = None
) -> str:
    """Generate torchrun command for multi-GPU training."""

    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc_per_node}",
        f"--nnodes={nnodes}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        script
    ]

    if script_args:
        cmd.extend(script_args)

    return " ".join(cmd)


def get_slurm_sbatch_script(
    script: str,
    job_name: str = "weightlab_train",
    nodes: int = 1,
    gpus_per_node: int = 8,
    cpus_per_task: int = 32,
    mem: str = "256G",
    time: str = "24:00:00",
    partition: str = "gpu",
    account: str = None,
    modules: List[str] = None,
    env_vars: Dict[str, str] = None,
    script_args: List[str] = None
) -> str:
    """Generate SLURM sbatch script for cluster training."""

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --nodes={nodes}",
        f"#SBATCH --ntasks-per-node={gpus_per_node}",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --time={time}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --gpus-per-node={gpus_per_node}",
    ]

    if account:
        lines.append(f"#SBATCH --account={account}")

    lines.append("")

    if modules:
        lines.append("module purge")
        for mod in modules:
            lines.append(f"module load {mod}")
        lines.append("")

    if env_vars:
        for k, v in env_vars.items():
            lines.append(f"export {k}={v}")
        lines.append("")

    # NCCL settings
    lines.extend([
        "export NCCL_DEBUG=INFO",
        "export NCCL_SOCKET_IFNAME=^docker0,lo",
        "export NCCL_IB_DISABLE=0",
        "export PYTHONFAULTHANDLER=1",
        ""
    ])

    # Command
    cmd = ["torchrun"]
    cmd.extend([
        f"--nproc_per_node={gpus_per_node}",
        f"--nnodes={nodes}",
        "--node_rank=$SLURM_NODEID",
        "--master_addr=$SLURM_NODELIST",
        "--master_port=29500",
        script
    ])

    if script_args:
        cmd.extend(script_args)

    lines.append(" ".join(cmd))

    return "\n".join(lines)
