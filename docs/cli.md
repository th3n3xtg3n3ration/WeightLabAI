# Command reference

```
weightlab [--device cuda|cpu] <command> [options]
```

`--device` goes **before** the command. Its default is `cuda` if PyTorch finds
a GPU, otherwise `cpu`. `weightlab <command> --help` prints the options of a
command.

## Weight files

### `generate`

Creates tensors and saves them as safetensors.

| Option | Meaning |
|---|---|
| `-o`, `--output` | Output file. Required |
| `--specs` | One or more `name:shape:dtype:init`. Required. Use the option once |
| `--seed` | Seed used for every tensor |

Values for `dtype` and `init` are on the [tensor engine](modules/tensor_engine.md)
page.

### `scan FILE`

Reports size, duplicates and suspicious tensors. `-v`, `--verbose` adds a line
per tensor.

### `compare FILE1 FILE2`

Lists tensors found in only one file and the difference of the others.

### `check FILE`

Runs the [integrity checks](modules/integrity_check.md). Exits with code 1 if
one fails. Warnings do not change the exit code.

| Option | Meaning |
|---|---|
| `--expected-hash` | Fail if the SHA256 of the file is different |
| `--json` | Print the summary as JSON after the report |

### `build`

Builds a transformer from its dimensions and prints the parameter count. It
saves nothing.

| Option | Default |
|---|---|
| `--vocab-size` | 32000 |
| `--hidden-size` | 768 |
| `--num-layers` | 12 |
| `--num-heads` | 12 |
| `--intermediate-size` | 3072 |
| `--max-seq-len` | 2048 |

## Models

These commands take a local folder or a Hugging Face model name. A name is
downloaded.

> `merge`, `quantize` and `eval` load models with `trust_remote_code=True`, so
> a model can run its own code on your machine. Use only models you trust.

### `merge`

```bash
weightlab merge --method slerp --models model_a model_b -o merged
```

| Option | Default | Meaning |
|---|---|---|
| `--models` | required | Models with the same architecture |
| `-o`, `--output` | required | Output folder |
| `--method` | `linear` | `linear`, `slerp`, `dare`, `ties`, `task_arithmetic` |
| `--weights` | equal | One weight per model. For `task_arithmetic`, one per model after the first |
| `--slerp-t` | 0.5 | Position between the two models |
| `--dare-prune-ratio` | 0.5 | Share of values dropped |
| `--ties-trim-ratio` | 0.3 | Share of smallest values trimmed |
| `--ties-elect-sign` | `sum` | `sum`, `max_freq` |
| `--dtype` | `float16` | `float16`, `bfloat16`, `float32` |
| `--eval` | off | Evaluate the merged model |

`slerp` needs exactly two models. For `dare`, `ties` and `task_arithmetic` the
first model is the base. See [Merging](merging.md).

### `quantize`

```bash
weightlab quantize --model my_model --method rtn --bits 4 -o quantized
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | Model to quantize |
| `-o`, `--output` | required | Output folder |
| `--method` | `rtn` | `rtn`, `gptq`, `awq`, `smoothquant`, `gguf` |
| `--bits` | 4 | 2, 3, 4 or 8 |
| `--group-size` | 128 | Values that share one scale |
| `--sym`, `--no-sym` | on | Symmetric or asymmetric RTN |
| `--alpha` | 0.5 | SmoothQuant strength |
| `--eval` | off | Evaluate and compare with the original |

`rtn` and `smoothquant` save ordinary weights that include the quantization
error, so the files are not smaller. See [Quantization](quantization.md).

`gptq` and `awq` need the `quantization` extra. `gguf` writes
`convert_gguf.sh`, which you run in the llama.cpp repository.

### `eval`

```bash
weightlab eval --model my_model --tasks perplexity,mmlu --limit 100
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | Model to evaluate |
| `--tasks` | `perplexity,mmlu` | Also `gsm8k`, `humaneval`, `truthfulqa` |
| `--limit` | all | Samples per task |
| `-o`, `--output` | `./eval_results` | Output folder |
| `--api-provider` | none | `openai`, `anthropic`, `gemini` |

For an API model, set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`.
Prefer this to `--api-key`, which leaves the key in your shell history.

### `train`

```bash
weightlab train --mode pretrain --model-type llama --max-steps 1000
```

Read [Pre-training](research/pretrain.md) first. `--mode inject` does not work
yet; see [Known limits](../README.md#known-limits).
