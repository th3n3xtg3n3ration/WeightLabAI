# Evaluation

```python
from weightlab import EvalConfig, EvaluationHarness

config = EvalConfig(
    model_path="./my_model",
    tasks=["perplexity", "mmlu"],
    device="cuda",
    dtype="float16",
    limit=100,  # samples per task; omit for the full benchmark
)

harness = EvaluationHarness(config)
results = harness.run_all()
harness.print_summary()
```

## Tasks

| Task | Method | Default dataset | Default split |
|------|--------|-----------------|---------------|
| `perplexity` | `evaluate_perplexity` | `wikitext` (`wikitext-2-raw-v1`) | `test` |
| `mmlu` | `evaluate_mmlu` | `cais/mmlu` | `test` |
| `gsm8k` | `evaluate_gsm8k` | `gsm8k` | `test` |
| `humaneval` | `evaluate_humaneval` | `openai_humaneval` | `test` |
| `truthfulqa` | `evaluate_truthfulqa` | `truthful_qa` | `validation` |

Datasets are downloaded from the Hugging Face Hub on first use.

**Warning:** `humaneval` runs model-written code. Each solution runs in a separate Python
process with a 10-second limit and without your environment variables, but this is not a
security sandbox: the code can still reach your files and the network. Run it in an
isolated container or VM.

## Closed APIs

Set `api_provider` to `"openai"`, `"anthropic"` or `"gemini"` and pass the provider's
model name as `model_path`. `api_key` and `api_base` are optional settings; keep keys in
environment variables rather than in code.

CLI equivalent: [`weightlab eval`](cli.md#eval).
