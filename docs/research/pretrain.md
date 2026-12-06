# Research Framework

High-level framework for pre-training and knowledge injection experiments with integrated WeightLab analysis.

## Classes

### `ResearchConfig`

Configuration for research experiments.

```python
from weightlab import ResearchConfig, create_pretrain_config, create_injection_config

# Pre-training config
config = create_pretrain_config(
    model_type="custom",           # "custom", "gpt2", "llama"
    vocab_size=50257,
    hidden_size=768,
    num_layers=12,
    num_heads=12,
    intermediate_size=3072,
    max_seq_len=1024,
    batch_size=4,
    gradient_accumulation=4,
    learning_rate=6e-4,
    weight_decay=0.1,
    warmup_steps=2000,
    max_steps=100000,
    fp16=True,
    dataset="Salesforce/wikitext",
    dataset_config="wikitext-103-raw-v1",
    experiment_name="pretrain_llama7b",
    scan_every_n_steps=10000
)

# Knowledge injection config
config = create_injection_config(
    model_type="meta-llama/Llama-2-7b-hf",
    method="lora",              # "lora", "continual", "editing"
    lora_rank=16,
    lora_alpha=32,
    max_steps=5000,
    batch_size=4,
    fp16=True,
    experiment_name="lora_injection"
)
```

### `WeightLabResearcher`

Main research controller combining training + weight analysis.

```python
from weightlab import WeightLabResearcher

researcher = WeightLabResearcher(config)
```

## Pre-training Pipeline

```python
# 1. Build model from scratch
researcher.build_model()  # No from_pretrained = from scratch

# 2. Run pre-training with periodic analysis
researcher.run_pretrain()

# Outputs:
# research_output/pretrain_exp/
#   ├── config.json
#   ├── checkpoint-*/           # HF checkpoints
#   ├── weights_step_0.safetensors
#   ├── weights_step_10000.safetensors
#   ├── analysis_step_0.json    # WeightLab analysis
#   ├── analysis_step_10000.json
#   └── final_model/            # Final model
```

### Analysis at Each Checkpoint

Every `scan_every_n_steps`:
- Weight distribution statistics
- Entropy per layer
- Duplicate detection
- Integrity check
- Saved as JSON for visualization

```python
# Manual analysis
researcher.analyze_checkpoint(step=5000)
```

## Knowledge Injection Pipeline

```python
# 1. Load pretrained model
researcher.build_model(from_pretrained="meta-llama/Llama-2-7b-hf")

# 2. Apply LoRA (for lora method)
researcher.setup_lora()

# 3. Run injection experiment
researcher.run_injection_experiment(
    knowledge_corpus="legal_documents.txt",
    method="lora"
)
```

### Methods

| Method | Description | Use Case |
|--------|-------------|----------|
| `lora` | Low-rank adapters | Efficient, preserves base |
| `continual` | Full fine-tuning | Max capacity, forgetting risk |
| `editing` | Surgical (ROME/MEMIT) | Single fact injection |

## Compare Weight Snapshots

```python
# Compare baseline vs post-injection
researcher._compare_weights("baseline", "post_injection")

# Output:
# - Per-tensor mean/max diff
# - Cosine similarity
# - Total change magnitude
# - Saved as diff_baseline_vs_post_injection.json
```

## Custom Training Loop Integration

```python
# Add custom callbacks
class CustomCallback:
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 500 == 0:
            # Custom logging
            pass

researcher.trainer.add_callback(CustomCallback())
```

## Distributed Training

```python
# Uses torchrun / SLURM automatically
# Configure in ResearchConfig:
config = create_pretrain_config(
    # ... other params
    # DDP/DeepSpeed/FSDP handled by HF Trainer
)
```

Launch:
```bash
# Multi-GPU
torchrun --nproc_per_node=8 examples/pretrain_example.py

# SLURM cluster
sbatch train.slurm
```

## Experiment Tracking

All configs saved as JSON:
```json
{
  "model_type": "custom",
  "hidden_size": 768,
  "num_layers": 12,
  "learning_rate": 6e-4,
  "max_steps": 100000,
  "experiment_name": "pretrain_llama7b"
}
```

## Visualization

```bash
# Generate plots + HTML report
python -m weightlab.visualization --experiment-dir research_output/pretrain_llama7b
```

Outputs:
- `weight_evolution.png` - Mean/std/entropy over steps
- `training_curves.png` - Loss, LR, grad norm
- `model_diff.png` - Baseline vs final
- `report.html` - Complete HTML report

## Example: Full Research Experiment

```python
from weightlab import create_pretrain_config, WeightLabResearcher

# Small test (CPU, 5k steps)
config = create_pretrain_config(
    hidden_size=512,
    num_layers=8,
    num_heads=8,
    max_steps=5000,
    fp16=False,
    experiment_name="test_run"
)

researcher = WeightLabResearcher(config)
researcher.build_model()
researcher.run_pretrain()

# Analyze results
from weightlab.visualization import WeightVisualizer
viz = WeightVisualizer("research_output/test_run/visualizations")
viz.plot_weight_stats_evolution("research_output/test_run/")
```

## Production Scale Config

```python
# Llama-7B scale (needs 8x A100 80GB)
config = create_pretrain_config(
    model_type="llama",
    vocab_size=32000,
    hidden_size=4096,
    num_layers=32,
    num_heads=32,
    intermediate_size=11008,
    max_seq_len=4096,
    batch_size=2,
    gradient_accumulation=16,
    learning_rate=3e-4,
    max_steps=200000,
    fp16=False,  # Use bf16 on H100/A100
    bf16=True,
    dataset="Salesforce/wikitext",
    dataset_config="wikitext-103-raw-v1",
    experiment_name="llama7b_100B_tokens"
)
```