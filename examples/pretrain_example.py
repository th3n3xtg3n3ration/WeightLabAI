#!/usr/bin/env python3
"""
Example: Pre-training a small model from scratch with WeightLab analysis
"""
from weightlab.research import WeightLabResearcher, create_pretrain_config

# Small config for quick testing (CPU/GPU)
config = create_pretrain_config(
    model_type="custom",
    vocab_size=50257,
    hidden_size=512,
    num_layers=8,
    num_heads=8,
    intermediate_size=2048,
    max_seq_len=512,
    batch_size=2,
    gradient_accumulation=8,
    max_steps=5000,  # Quick test
    dataset="Salesforce/wikitext",
    dataset_config="wikitext-2-raw-v1",  # Smaller dataset
    fp16=False,  # CPU compatible
    experiment_name="pretrain_small_test",
    scan_every_n_steps=1000
)

print("="*60)
print("PRE-TRAINING EXPERIMENT")
print("="*60)
print(f"Model: {config.hidden_size}d, {config.num_layers}L, {config.num_heads}H")
print(f"Dataset: {config.dataset_name}/{config.dataset_config}")
print(f"Steps: {config.max_steps}")
print(f"Output: {config.output_dir}/{config.experiment_name}")

researcher = WeightLabResearcher(config)
researcher.build_model()  # From scratch
researcher.run_pretrain()

print("\nPre-training complete! Check outputs in:")
print(f"  {config.output_dir}/{config.experiment_name}/")
