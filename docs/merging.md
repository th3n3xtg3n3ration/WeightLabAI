# Model Merging

Combine models that share the same architecture.

```python
from weightlab import merge_models

merged = merge_models(
    ["model_a", "model_b", "model_c"],
    method="ties",
    weights=[0.5, 0.3, 0.2],
    ties_trim_ratio=0.3,
    output_dir="./merged_ties",
)
```

## Methods

| Method | Idea | Options (default) |
|--------|------|-------------------|
| `linear` | Weighted average | `weights` |
| `slerp` | Spherical interpolation between two models | `slerp_t` (0.5) |
| `dare` | Randomly drop and rescale differences from the base | `dare_prune_ratio` (0.5) |
| `ties` | Trim small differences from the base, resolve sign conflicts | `ties_trim_ratio` (0.3), `ties_elect_sign` (`"sum"`) |
| `task_arithmetic` | Add finetune deltas to a base model | `weights` |

`dare`, `ties` and `task_arithmetic` treat the **first model as the base**. For `dare` and
`ties`, pass one weight per model, including the base; the base's own weight has no effect,
and each other weight scales that model's difference from the base. For `task_arithmetic`,
pass one weight per finetuned model.



```python
merged = merge_models(["base", "ft_math", "ft_code"], method="task_arithmetic")
```

## Step by step

```python
from weightlab import MergeConfig, ModelMerger

config = MergeConfig(method="slerp", models=["model_1", "model_2"], slerp_t=0.5, device="cpu")
merger = ModelMerger(config)
merger.load_models()
merged = merger.merge()
merger.save_merged(merged, "./merged_slerp")
```

`device` defaults to `"cuda"` and `dtype` to `"float16"`.
CLI equivalent: [`weightlab merge`](cli.md#merge).
