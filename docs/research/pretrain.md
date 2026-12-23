# Pre-training

`WeightLabResearcher` trains a model from scratch with the Hugging Face
`Trainer`. At regular steps it saves the weights and analyzes them, so you can
see how they change.

## Before you start

- The tokenizer and the dataset are downloaded from Hugging Face.
- Use `model_type="llama"`. With `custom` or `gpt2` the run stops at the first
  weight analysis, because these models have tied embeddings.
- `fp16` is on by default and needs a GPU. Set `fp16=False` on a CPU.
- Each analysis saves a full copy of the weights. Check your disk space.

## Train a small model

```python
from weightlab import WeightLabResearcher, create_pretrain_config

config = create_pretrain_config(
    model_type="llama",
    hidden_size=256, num_layers=4, num_heads=4, intermediate_size=1024,
    max_seq_len=256, batch_size=2, max_steps=1000,
    dataset="Salesforce/wikitext", dataset_config="wikitext-2-raw-v1",
    fp16=False,
    scan_every_n_steps=500, save_steps=500, eval_steps=500,
    experiment_name="small_llama",
)
researcher = WeightLabResearcher(config)
researcher.build_model()
researcher.run_pretrain()
```

Start small. Run the full size only after a short run finishes.

## What you get

Everything is in `research_output/small_llama/`:

| File | Content |
|---|---|
| `config.json` | Settings of the run |
| `checkpoint-*/` | Training checkpoints. The last five are kept |
| `weights_step_*.safetensors` | Weights at each analysis |
| `analysis_step_*.json` | Statistics and integrity of those weights |
| `final_model/` | Trained model and tokenizer |

## Main settings

| Setting | Default | Meaning |
|---|---|---|
| `model_type` | `custom` | Also `gpt2`, `llama`, `mistral`, `qwen2`, `gemma`, `bert`, `roberta`, `t5` |
| `hidden_size`, `num_layers`, `num_heads` | 768, 12, 12 | Size of the model |
| `max_seq_len` | 1024 | Tokens per example |
| `batch_size`, `gradient_accumulation` | 4, 4 | Examples per step: their product |
| `learning_rate` | 6e-4 | Highest learning rate |
| `max_steps` | 100000 | Length of the training |
| `scan_every_n_steps` | 10000 | Steps between two analyses |
| `fp16`, `bf16` | on, off | Mixed precision. Turn on one at most |

## Compare two moments

```bash
weightlab compare research_output/small_llama/weights_step_500.safetensors \
                  research_output/small_llama/weights_step_1000.safetensors
```

## Several GPUs

Start your training script with `torchrun`, one process per GPU:

```bash
torchrun --nproc_per_node=8 train.py
```

## Knowledge injection

The injection pipeline does not run yet. See
[Known limits](../../README.md#known-limits).
