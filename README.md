<div align="center">
<img src="assets/logo.svg" alt="WeightLab AI logo" width="120" />

# WeightLab AI

Inspect, compare and check the weights of a language model.

[![CI](https://github.com/th3n3xtg3n3ration/WeightLabAI/actions/workflows/ci.yml/badge.svg)](https://github.com/th3n3xtg3n3ration/WeightLabAI/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
</div>

WeightLab reads a `.safetensors` file and reports its size, statistics,
duplicate tensors and broken values. It can also show what changed between two
checkpoints. Around that core are tools to generate, merge, quantize, train and
evaluate models.

**Status: beta.** The core tools work. Some research features are incomplete;
read [Known limits](#known-limits) before you rely on them.

## Install

Install from source:

```bash
git clone https://github.com/th3n3xtg3n3ration/WeightLabAI.git
cd WeightLabAI
pip install -e .
```

Do not run `pip install weightlab`. That name on PyPI belongs to a different
project.

[Installation](docs/installation.md) covers the optional packages.

## First run

These commands run on a CPU and download nothing.

**1. Generate a small weight file.**

```bash
weightlab generate -o a.safetensors --seed 42 \
  --specs embedding.weight:1000,64:FP32:XAVIER_UNIFORM \
          layer.weight:64,64:FP32:ORTHOGONAL \
          layer.bias:64:FP32:ZEROS
```

**2. Scan it.**

```
$ weightlab scan a.safetensors
File: a.safetensors
Total params: 68,160
Total size: 0.26 MB
Tensors: 3

Suspicious patterns (2):
  layer.bias: Low entropy (0.0000) - possible constant/pattern
  layer.bias: Zero standard deviation - constant tensor
```

The bias is all zeros, so the scanner points it out. In a new model that is
normal. In a trained model it is worth a look.

**3. Check it.** The command exits with code 1 if a check fails, so it can stop
a CI job:

```bash
weightlab check a.safetensors
```

The [quick start](docs/quickstart.md) continues with comparing two files and
using the Python API.

## What it does

| Task | Command | Notes |
|---|---|---|
| Generate weights | `generate` | Xavier, Kaiming, orthogonal, normal, zeros, ones |
| Scan a file | `scan` | Size, statistics, entropy, duplicates |
| Compare two files | `compare` | Difference and cosine similarity per tensor |
| Check a file | `check` | SHA256, NaN and Inf, empty tensors, format |
| Count a model's parameters | `build` | Transformer from its dimensions |
| Merge models | `merge` | Linear, SLERP, DARE, TIES, task arithmetic |
| Quantize a model | `quantize` | RTN, GPTQ, AWQ, SmoothQuant, GGUF preparation |
| Evaluate a model | `eval` | Perplexity, MMLU, GSM8K, HumanEval, TruthfulQA |
| Train a model | `train` | From scratch, with regular weight analysis |

The [command reference](docs/cli.md) lists every option. Tokenizer training,
multi-GPU helpers and plots are available from Python only.

## Known limits

- **Knowledge injection does not run yet.** `weightlab train --mode inject` and
  `run_injection_experiment()` stop with an error. `setup_lora()` can still
  attach LoRA adapters to a model.
- **Model editing (ROME, MEMIT) is not implemented.** The code visits the
  layers but changes no weights.
- **Weight analysis fails on models with tied embeddings.** This includes the
  default `custom` model type and `gpt2`. Use `model_type="llama"` for
  pre-training, otherwise the run stops at the first analysis.
- **RTN and SmoothQuant do not make the saved files smaller.** The result is
  saved as ordinary weights that include the quantization error.
- **GGUF is not exported directly.** WeightLab saves the model and writes a
  script that you run in the llama.cpp repository.
- **SmoothQuant is a simplified version** of the published method. It calibrates
  on random inputs.
- **DARE and TIES use the first model as the base** and merge the differences
  from it, so the order of the models matters.
- **HumanEval runs model-written code.** It uses a separate process with a time
  limit, which is not a security sandbox. Use a container for models you do not
  trust.

## Documentation

| Page | Read it to |
|---|---|
| [Installation](docs/installation.md) | Install WeightLab and its optional packages |
| [Quick start](docs/quickstart.md) | Generate, scan, compare and check a file |
| [Command reference](docs/cli.md) | Look up a command or option |
| [Tensor engine](docs/modules/tensor_engine.md) | Generate weights from Python |
| [Weight scanner](docs/modules/weight_scanner.md) | Understand what a scan reports |
| [Integrity checker](docs/modules/integrity_check.md) | Check files in CI |
| [Model builder](docs/modules/model_builder.md) | Check weights against an architecture |
| [Merging](docs/merging.md) | Choose a merge method |
| [Quantization](docs/quantization.md) | Choose a quantization method |
| [Evaluation](docs/evaluation.md) | Run benchmarks |
| [Visualization](docs/visualization.md) | Make plots and HTML reports |
| [Pre-training](docs/research/pretrain.md) | Train a model and follow its weights |
| [Tokenizers](docs/research/tokenizer.md) | Train a tokenizer |
| [Distributed training](docs/research/distributed.md) | Use several GPUs |

## Contributing

Bug reports and pull requests are welcome. Start with
[CONTRIBUTING.md](CONTRIBUTING.md). To run the tests:

```bash
pip install -e ".[dev,visualization]"
pytest
```

## Citation

```bibtex
@software{weightlab2026,
  title   = {WeightLab AI},
  author  = {WeightLab AI Team},
  year    = {2026},
  url     = {https://github.com/th3n3xtg3n3ration/WeightLabAI},
  version = {0.2.0}
}
```

## License

MIT. See [LICENSE](LICENSE).
