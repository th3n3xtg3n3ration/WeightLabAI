# Visualization

```bash
pip install -e ".[visualization]"
```

## HTML report

```bash
weightlab-viz --experiment-dir research_output/my_experiment --output report.html
```

`python -m weightlab.visualization` accepts the same options. The report is written inside
the experiment directory.

```python
from weightlab import generate_report

generate_report("research_output/my_experiment", output_file="report.html")
```

## Individual plots

```python
from weightlab import TensorEngine, WeightVisualizer

viz = WeightVisualizer(output_dir="./visualizations")
weights = TensorEngine(device="cpu").load_safetensors("my_weights.safetensors")
viz.plot_weight_distribution(weights, title="My weights")
```

| Method | Input | Default file |
|--------|-------|--------------|
| `plot_weight_distribution` | Dict of tensors | `weight_dist.png` |
| `plot_weight_stats_evolution` | Directory of analysis files | `weight_evolution.png` |
| `plot_training_curves` | Trainer state file | `training_curves.png` |
| `plot_model_comparison` | Weight diff file | `model_diff.png` |
| `plot_quantization_comparison` | Quantization results file | `quant_comparison.png` |
| `plot_merge_analysis` | Merge output directory | `merge_analysis.png` |

Pass `save_name` to change the file name.
