# Distributed Training

```bash
pip install -e ".[distributed]"
```

## Launch

```bash
torchrun --nproc_per_node=8 train.py
```

The helpers return the launch command or script as text; they do not run it.

```python
from weightlab import get_slurm_sbatch_script, get_torchrun_command

print(get_torchrun_command("train.py", nproc_per_node=8))

script = get_slurm_sbatch_script(
    "train.py",
    nodes=2,
    gpus_per_node=8,
    time="24:00:00",
    partition="gpu",
)
with open("train.slurm", "w") as f:
    f.write(script)
```

Then submit it with `sbatch train.slurm`.

## Configuration

```python
from weightlab import DistributedConfig, setup_distributed

config = DistributedConfig(backend="nccl", mixed_precision="fp16")
info = setup_distributed(config)  # call inside a launched process
```

| Option | Default | Purpose |
|--------|---------|---------|
| `backend` | `"nccl"` | Use `"gloo"` for CPU |
| `use_deepspeed` | `False` | Enable DeepSpeed |
| `zero_stage` | `2` | DeepSpeed ZeRO stage |
| `offload_optimizer`, `offload_param` | `False` | DeepSpeed CPU offload |
| `use_fsdp` | `False` | Enable FSDP |
| `fsdp_sharding_strategy` | `"FULL_SHARD"` | FSDP sharding |
| `mixed_precision` | `"fp16"` | Precision mode |
| `gradient_accumulation_steps` | `1` | Accumulation steps |
| `gradient_clipping` | `1.0` | Gradient norm limit |
