#!/usr/bin/env python3
"""
Visualization & Analysis for WeightLab
Weight distributions, training curves, comparison plots
"""
import argparse
import json
import os

import matplotlib

matplotlib.use('Agg')  # Non-interactive backend
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch


class WeightVisualizer:
    """Visualize weight statistics and training dynamics."""

    def __init__(self, output_dir: str = "./visualizations"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")

    def plot_weight_distribution(
        self,
        weights: Dict[str, torch.Tensor],
        title: str = "Weight Distribution",
        save_name: str = "weight_dist.png",
        layers_filter: Optional[List[str]] = None
    ):
        """Plot histogram of weight values per layer."""

        # Filter layers
        if layers_filter:
            weights = {k: v for k, v in weights.items() if any(f in k for f in layers_filter)}

        n_layers = len(weights)
        if n_layers == 0:
            return

        # Create subplots
        cols = min(4, n_layers)
        rows = (n_layers + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        if n_layers == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()

        for idx, (name, tensor) in enumerate(weights.items()):
            ax = axes[idx]
            data = tensor.flatten().float().cpu().numpy()

            # Sample for speed
            if len(data) > 100000:
                data = np.random.choice(data, 100000, replace=False)

            ax.hist(data, bins=100, alpha=0.7, density=True, edgecolor='black', linewidth=0.3)
            ax.set_title(f"{name}\nμ={data.mean():.4f}, σ={data.std():.4f}", fontsize=9)
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for idx in range(n_layers, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")

    def plot_weight_stats_evolution(
        self,
        analysis_dir: str,
        save_name: str = "weight_evolution.png"
    ):
        """Plot weight statistics evolution across training steps."""

        analysis_dir = Path(analysis_dir)
        json_files = sorted(analysis_dir.glob("analysis_step_*.json"))

        if not json_files:
            print("No analysis files found")
            return

        # Collect stats
        steps = []
        stats = {}

        for f in json_files:
            with open(f) as fp:
                data = json.load(fp)

            step = data["step"]
            steps.append(step)

            for layer_name, layer_stats in data.get("tensor_stats", {}).items():
                if layer_name not in stats:
                    stats[layer_name] = {"mean": [], "std": [], "entropy": [], "unique_ratio": []}

                stats[layer_name]["mean"].append(layer_stats["mean"])
                stats[layer_name]["std"].append(layer_stats["std"])
                stats[layer_name]["entropy"].append(layer_stats["entropy"])
                stats[layer_name]["unique_ratio"].append(layer_stats["unique_ratio"])

        # Plot evolution for each stat type
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()

        stat_names = ["mean", "std", "entropy", "unique_ratio"]
        titles = ["Mean", "Std Dev", "Entropy", "Unique Ratio"]

        for ax, stat, title in zip(axes, stat_names, titles):
            # Plot subset of layers (every Nth)
            layer_names = list(stats.keys())
            for i in range(0, len(layer_names), max(1, len(layer_names)//10)):
                layer = layer_names[i]
                ax.plot(steps, stats[layer][stat], label=layer, alpha=0.7, linewidth=1)

            ax.set_title(f"Weight {title} Evolution")
            ax.set_xlabel("Step")
            ax.set_ylabel(title)
            ax.grid(True, alpha=0.3)
            if len(layer_names) <= 10:
                ax.legend(fontsize=6, loc='upper right')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")

    def plot_model_comparison(
        self,
        diff_file: str,
        save_name: str = "model_diff.png"
    ):
        """Plot weight differences between two models."""

        with open(diff_file) as f:
            diff = json.load(f)

        differences = diff.get("differences", {})

        # Collect metrics
        layer_names = []
        mean_diffs = []
        max_diffs = []
        cos_sims = []

        for name, d in differences.items():
            if d.get("shapes_match", True) and d.get("dtypes_match", True):
                layer_names.append(name)
                mean_diffs.append(d["mean_abs_diff"])
                max_diffs.append(d["max_abs_diff"])
                cos_sims.append(d["cosine_sim"])

        if not layer_names:
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Mean abs diff
        axes[0].barh(range(len(layer_names)), mean_diffs, color='coral')
        axes[0].set_yticks(range(len(layer_names)))
        axes[0].set_yticklabels([n.split(".")[-1] for n in layer_names], fontsize=7)
        axes[0].set_xlabel("Mean Abs Diff")
        axes[0].set_title("Mean Absolute Difference")
        axes[0].grid(True, alpha=0.3)

        # Max abs diff
        axes[1].barh(range(len(layer_names)), max_diffs, color='steelblue')
        axes[1].set_yticks(range(len(layer_names)))
        axes[1].set_yticklabels([])
        axes[1].set_xlabel("Max Abs Diff")
        axes[1].set_title("Max Absolute Difference")
        axes[1].grid(True, alpha=0.3)

        # Cosine similarity
        axes[2].barh(range(len(layer_names)), cos_sims, color='seagreen')
        axes[2].set_yticks(range(len(layer_names)))
        axes[2].set_yticklabels([])
        axes[2].set_xlabel("Cosine Similarity")
        axes[2].set_title("Cosine Similarity (1=identical)")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")

    def plot_training_curves(
        self,
        trainer_state_file: str,
        save_name: str = "training_curves.png"
    ):
        """Plot training loss, learning rate, etc."""

        with open(trainer_state_file) as f:
            state = json.load(f)

        log_history = state.get("log_history", [])

        if not log_history:
            return

        steps = [h.get("step", 0) for h in log_history]
        train_loss = [h.get("loss", 0) for h in log_history]
        eval_loss = [h.get("eval_loss", 0) for h in log_history if "eval_loss" in h]
        eval_steps = [h.get("step", 0) for h in log_history if "eval_loss" in h]
        lr = [h.get("learning_rate", 0) for h in log_history if "learning_rate" in h]
        lr_steps = [h.get("step", 0) for h in log_history if "learning_rate" in h]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Training loss
        axes[0, 0].plot(steps, train_loss, 'b-', alpha=0.7, label='Train Loss')
        if eval_loss:
            axes[0, 0].plot(eval_steps, eval_loss, 'r-', alpha=0.7, label='Eval Loss')
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Training Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_yscale('log')

        # Learning rate
        axes[0, 1].plot(lr_steps, lr, 'g-')
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].set_ylabel("Learning Rate")
        axes[0, 1].set_title("Learning Rate Schedule")
        axes[0, 1].grid(True, alpha=0.3)

        # Loss moving average
        if len(train_loss) > 10:
            window = min(50, len(train_loss)//10)
            ma = np.convolve(train_loss, np.ones(window)/window, mode='valid')
            ma_steps = steps[window-1:]
            axes[1, 0].plot(ma_steps, ma, 'orange', label=f'MA({window})')
            axes[1, 0].plot(steps, train_loss, 'b-', alpha=0.3)
            axes[1, 0].set_xlabel("Step")
            axes[1, 0].set_ylabel("Loss")
            axes[1, 0].set_title("Loss (Moving Average)")
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].set_yscale('log')

        # Gradient norm (if available)
        grad_norm = [h.get("grad_norm", 0) for h in log_history if "grad_norm" in h]
        grad_steps = [h.get("step", 0) for h in log_history if "grad_norm" in h]
        if grad_norm:
            axes[1, 1].plot(grad_steps, grad_norm, 'purple')
            axes[1, 1].set_xlabel("Step")
            axes[1, 1].set_ylabel("Grad Norm")
            axes[1, 1].set_title("Gradient Norm")
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, "Grad norm not logged", ha='center', va='center', transform=axes[1, 1].transAxes)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")

    def plot_quantization_comparison(
        self,
        results_file: str,
        save_name: str = "quant_comparison.png"
    ):
        """Plot quantization vs FP16 comparison."""

        with open(results_file) as f:
            results = json.load(f)

        quant = results.get("quantized", {})
        fp16 = results.get("fp16", {})

        if not quant or not fp16:
            return

        tasks = []
        fp16_scores = []
        quant_scores = []

        for task in quant:
            if task in fp16:
                tasks.append(task)

                if task == "perplexity":
                    # Lower is better
                    fp16_scores.append(fp16[task]["perplexity"])
                    quant_scores.append(quant[task]["perplexity"])
                elif task == "mmlu":
                    fp16_scores.append(fp16[task]["overall_accuracy"])
                    quant_scores.append(quant[task]["overall_accuracy"])
                elif task == "gsm8k":
                    fp16_scores.append(fp16[task]["accuracy"])
                    quant_scores.append(quant[task]["accuracy"])
                elif task == "humaneval":
                    fp16_scores.append(fp16[task]["pass_at_1"])
                    quant_scores.append(quant[task]["pass_at_1"])
                elif task == "truthfulqa":
                    fp16_scores.append(fp16[task]["accuracy"])
                    quant_scores.append(quant[task]["accuracy"])

        if not tasks:
            return

        x = np.arange(len(tasks))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 5))

        bars1 = ax.bar(x - width/2, fp16_scores, width, label='FP16', color='steelblue', alpha=0.8)
        bars2 = ax.bar(x + width/2, quant_scores, width, label='Quantized', color='coral', alpha=0.8)

        ax.set_xlabel("Task")
        ax.set_ylabel("Score")
        ax.set_title("Quantization vs FP16 Performance")
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar in bars1:
            ax.annotate(f'{bar.get_height():.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

        for bar in bars2:
            ax.annotate(f'{bar.get_height():.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")

    def plot_merge_analysis(
        self,
        merge_dir: str,
        save_name: str = "merge_analysis.png"
    ):
        """Plot model merging analysis."""

        merge_dir = Path(merge_dir)

        # Look for baseline vs merged analysis
        baseline_files = list(merge_dir.glob("analysis_step_baseline.json"))
        merged_files = list(merge_dir.glob("analysis_step_post_*.json"))

        if not baseline_files or not merged_files:
            return

        with open(baseline_files[0]) as f:
            baseline = json.load(f)
        with open(merged_files[0]) as f:
            merged = json.load(f)

        # Compare per-layer stats
        bl_stats = baseline.get("tensor_stats", {})
        mg_stats = merged.get("tensor_stats", {})

        common_layers = set(bl_stats.keys()) & set(mg_stats.keys())

        if not common_layers:
            return

        layers = sorted(common_layers)
        bl_entropy = [bl_stats[l]["entropy"] for l in layers]
        mg_entropy = [mg_stats[l]["entropy"] for l in layers]
        bl_std = [bl_stats[l]["std"] for l in layers]
        mg_std = [mg_stats[l]["std"] for l in layers]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        x = np.arange(len(layers))
        width = 0.35

        axes[0].bar(x - width/2, bl_entropy, width, label='Baseline', alpha=0.8)
        axes[0].bar(x + width/2, mg_entropy, width, label='Merged', alpha=0.8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([l.split(".")[-1] for l in layers], rotation=45, ha='right', fontsize=7)
        axes[0].set_ylabel("Entropy")
        axes[0].set_title("Entropy Change After Merge")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')

        axes[1].bar(x - width/2, bl_std, width, label='Baseline', alpha=0.8)
        axes[1].bar(x + width/2, mg_std, width, label='Merged', alpha=0.8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([l.split(".")[-1] for l in layers], rotation=45, ha='right', fontsize=7)
        axes[1].set_ylabel("Std Dev")
        axes[1].set_title("Std Dev Change After Merge")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(self.output_dir / save_name, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {self.output_dir / save_name}")


def generate_report(
    experiment_dir: str,
    output_file: str = "report.html"
):
    """Generate HTML report with all visualizations."""

    experiment_dir = Path(experiment_dir)
    viz_dir = experiment_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)
    output_path = experiment_dir / output_file

    visualizer = WeightVisualizer(str(viz_dir))

    # Generate all plots
    print("Generating visualizations...")

    # 1. Weight evolution
    if (experiment_dir / "analysis_step_0.json").exists():
        visualizer.plot_weight_stats_evolution(str(experiment_dir))

    # 2. Model diff
    diff_files = list(experiment_dir.glob("diff_*.json"))
    for diff_f in diff_files:
        visualizer.plot_model_comparison(str(diff_f), diff_f.stem + ".png")

    # 3. Training curves
    trainer_state = experiment_dir / "trainer_state.json"
    if trainer_state.exists():
        visualizer.plot_training_curves(str(trainer_state))

    # 4. Quantization comparison
    quant_results = experiment_dir / "quantization_results.json"
    if quant_results.exists():
        visualizer.plot_quantization_comparison(str(quant_results))

    # 5. Merge analysis
    if (experiment_dir / "analysis_step_baseline.json").exists():
        visualizer.plot_merge_analysis(str(experiment_dir))

    # Generate HTML report
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>WeightLab Experiment Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 40px; }}
        .plot {{ margin: 20px 0; text-align: center; }}
        .plot img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; }}
        .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }}
        .metric {{ background: #ecf0f1; padding: 20px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #2c3e50; }}
        .metric-label {{ color: #7f8c8d; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #3498db; color: white; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>WeightLab Experiment Report</h1>
        <p>Experiment directory: <code>{experiment_dir}</code></p>
        
        <h2>Visualizations</h2>
"""

    # Add all generated plots
    for img in sorted(viz_dir.glob("*.png")):
        img_src = Path(os.path.relpath(img, output_path.parent)).as_posix()
        html += f"""
        <div class="plot">
            <h3>{img.stem.replace('_', ' ').title()}</h3>
            <img src="{img_src}" alt="{img.stem}">
        </div>
"""

    # Add metrics tables if available
    for json_f in experiment_dir.glob("*results.json"):
        with open(json_f) as f:
            data = json.load(f)

        html += f"<h2>{json_f.stem}</h2>"

        if isinstance(data, dict):
            html += "<table><tr><th>Metric</th><th>Value</th></tr>"
            for k, v in flatten_dict(data).items():
                html += f"<tr><td>{k}</td><td>{v}</td></tr>"
            html += "</table>"

    html += """
    </div>
</body>
</html>
"""

    with open(output_path, "w") as f:
        f.write(html)

    print(f"Report generated: {output_path}")
    return str(output_path)


def flatten_dict(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    """Flatten nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def main(argv: Optional[List[str]] = None) -> None:
    """Command-line entry point for report generation."""
    parser = argparse.ArgumentParser(description="Generate a WeightLab experiment report")
    parser.add_argument("--experiment-dir", required=True, help="Experiment output directory")
    parser.add_argument(
        "--output", default="report.html", help="Report file, relative to the experiment directory"
    )

    args = parser.parse_args(argv)
    if not Path(args.experiment_dir).is_dir():
        parser.error(f"experiment directory not found: {args.experiment_dir}")

    generate_report(args.experiment_dir, args.output)


if __name__ == "__main__":
    main()
