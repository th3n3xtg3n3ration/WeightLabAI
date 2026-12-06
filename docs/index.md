# WeightLab AI Documentation

Welcome to WeightLab AI - a comprehensive research platform for LLM weight analysis, generation, training, and optimization.

## Table of Contents

1. [Installation](installation.md)
2. [Quick Start](quickstart.md)
3. [Core Modules](modules/index.md)
   - [Tensor Engine](modules/tensor_engine.md)
   - [Weight Scanner](modules/weight_scanner.md)
   - [Integrity Checker](modules/integrity_check.md)
   - [Model Builder](modules/model_builder.md)
4. [Research Framework](research/index.md)
   - [Pre-training](research/pretrain.md)
   - [Knowledge Injection](research/injection.md)
   - [Tokenizer Training](research/tokenizer.md)
   - [Distributed Training](research/distributed.md)
5. [Evaluation](evaluation.md)
6. [Model Merging](merging.md)
7. [Quantization](quantization.md)
8. [Visualization](visualization.md)
9. [CLI Reference](cli.md)
10. [API Reference](api/index.md)
11. [Contributing](../CONTRIBUTING.md)
12. [Changelog](../CHANGELOG.md)

## Overview

WeightLab AI provides a unified toolkit for:

- **Weight Generation**: Mathematical initialization (Xavier, Kaiming, Orthogonal) with multiple precisions
- **Weight Analysis**: Entropy, duplicate detection, statistical analysis, pattern detection
- **Integrity Verification**: SHA256, NaN/Inf detection, format validation
- **Model Reconstruction**: Build models from specifications, load weights with detailed reports
- **Pre-training Research**: From-scratch training with periodic weight analysis
- **Knowledge Injection**: LoRA, Continual Pre-training, Model Editing (ROME/MEMIT)
- **Custom Tokenizers**: BPE, WordPiece, Unigram training from corpus
- **Distributed Training**: DDP, DeepSpeed ZeRO, FSDP with SLURM/torchrun launchers
- **Evaluation Harness**: Perplexity, MMLU, GSM8K, HumanEval, TruthfulQA
- **Model Merging**: Linear, SLERP, DARE, TIES, Task Arithmetic
- **Quantization**: RTN, GPTQ, AWQ, SmoothQuant, GGUF export
- **Visualization**: Weight distributions, training curves, comparison plots, HTML reports

## Architecture

```
weightlab/
├── tensor_engine.py      # Weight generation engine
├── weight_scanner.py     # Pattern analysis & anomaly detection
├── integrity_check.py    # File validation & verification
├── model_builder.py      # Model reconstruction from specs
├── research.py           # Pre-train & injection framework
├── tokenizer_trainer.py  # Custom tokenizer training
├── distributed_train.py  # Multi-GPU/Node utilities
├── evaluation.py         # Standard benchmarks
├── model_merging.py      # SLERP, DARE, TIES, Task Arithmetic
├── quantization.py       # PTQ/QAT methods
├── visualization.py      # Plots & HTML reports
└── cli.py                # Command-line interface
```

## Citation

If you use WeightLab AI in your research, please cite:

```bibtex
@software{weightlab2026,
  title = {WeightLab AI: Comprehensive Research Platform for LLM Weight Analysis},
  author = {WeightLab AI Team},
  year = {2026},
  url = {https://github.com/th3n3xtg3n3ration/WeightLabAI}
}
```

## License

MIT License - see [LICENSE](../LICENSE) for details.