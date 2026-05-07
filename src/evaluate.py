"""
Model evaluation module for the Smart Traffic Prediction System.
Compares models and generates evaluation visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os


def load_results():
    """Load saved model comparison results."""
    results = joblib.load("models/model_results.pkl")
    return results


def print_comparison_table(results):
    """Print a formatted comparison table."""
    print("\n" + "=" * 65)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 65)
    print(f"{'Model':<22} {'RMSE':>12} {'MAE':>12} {'R2 Score':>12}")
    print("-" * 60)
    for name, m in results.items():
        print(f"{name:<22} {m['rmse']:>12.2f} {m['mae']:>12.2f} {m['r2']:>12.4f}")
    print("-" * 60)

    best = max(results, key=lambda k: results[k]["r2"])
    print(f"\n[BEST] Best Model: {best}")
    print(f"   R2 Score: {results[best]['r2']:.4f}")
    print(f"   RMSE:     {results[best]['rmse']:.2f}")
    print(f"   MAE:      {results[best]['mae']:.2f}")

    return best


def plot_model_comparison(results, save_dir="notebooks"):
    """Create a bar chart comparing model metrics."""
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    model_names = list(results.keys())
    colors = ["#3498db", "#2ecc71", "#9b59b6"]

    metrics_list = [
        ("RMSE", [results[n]["rmse"] for n in model_names], "lower is better"),
        ("MAE", [results[n]["mae"] for n in model_names], "lower is better"),
        ("R² Score", [results[n]["r2"] for n in model_names], "higher is better"),
    ]

    for ax, (metric_name, values, note) in zip(axes, metrics_list):
        bars = ax.bar(model_names, values, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(f"{metric_name}\n({note})", fontsize=14)
        ax.set_ylabel(metric_name)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    plt.suptitle("🔍 Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[OK] Saved model comparison chart to {save_dir}/model_comparison.png")


def run_evaluation():
    """Run the full evaluation pipeline."""
    results = load_results()
    best = print_comparison_table(results)
    plot_model_comparison(results)
    return results, best


if __name__ == "__main__":
    run_evaluation()
