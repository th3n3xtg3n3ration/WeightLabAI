# Installation

You need Python 3.9 or newer and PyTorch 2.0 or newer. CI tests Python 3.10 to
3.12. A GPU is optional: the core tools also run on a CPU.

## Install from source

```bash
git clone https://github.com/th3n3xtg3n3ration/WeightLabAI.git
cd WeightLabAI
pip install -e .
```

Do not run `pip install weightlab`. That name on PyPI belongs to a different
project.

## Check that it works

```bash
python -c "import weightlab; print(weightlab.__version__)"
weightlab --help
```

The first command prints `0.2.0`.

## Optional packages

Install only what you need:

| Command | Adds |
|---|---|
| `pip install -e ".[visualization]"` | Plots and HTML reports |
| `pip install -e ".[research]"` | LoRA and bitsandbytes |
| `pip install -e ".[quantization]"` | GPTQ and AWQ |
| `pip install -e ".[distributed]"` | DeepSpeed and FairScale |
| `pip install -e ".[dev]"` | Test and lint tools |

## Problems

**PyTorch does not see the GPU.** Check with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False` on a machine with an NVIDIA GPU, install the PyTorch build
for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

**You are on a Mac.** WeightLab uses the CPU. It does not select the Apple GPU
by itself.
