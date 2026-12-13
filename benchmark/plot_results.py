import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

WHITE = "#FFFFFF"
BEIGE = "#F4ECE1"
BROWN = "#5C4033"
BLACK = "#111111"

MODEL_COLORS = {
    "EmbeddingGemma 2": BROWN,
    "MiniLM-L6-v2": BLACK,
}
WIDTH = 0.34


def style_axis(ax):
    ax.set_facecolor(BEIGE)
    ax.grid(axis="y", color=WHITE, linewidth=1.2)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BROWN)
    ax.spines["bottom"].set_color(BROWN)
    ax.tick_params(colors=BLACK)


def model_legend(fig, models):
    handles = [Patch(color=MODEL_COLORS.get(m, BROWN), label=m) for m in models]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.06))


def label_bars(ax, bars, fmt):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h, fmt.format(h), ha="center", va="bottom", fontsize=8, color=BLACK)


def plot_retrieval(rows, out_dir):
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    top_k = rows[0].get("top_k", 6) if rows else 6
    metrics = [("recall_at_1", "Recall@1"), ("recall_at_k", f"Recall@{top_k}"), ("mrr", "MRR")]

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(WHITE)

    x = np.arange(len(metrics))
    for ax, ds_name in zip(axes, datasets):
        style_axis(ax)
        for i, model in enumerate(models):
            rec = next(r for r in rows if r["dataset"] == ds_name and r["model"] == model)
            bars = ax.bar(x + (i - 0.5) * WIDTH, [rec[k] for k, _ in metrics], WIDTH, color=MODEL_COLORS.get(model, BROWN))
            label_bars(ax, bars, "{:.0f}%")
        ax.set_title(ds_name, color=BLACK, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in metrics])
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Score (%)", color=BLACK)
    model_legend(fig, models)
    fig.tight_layout()
    fig.savefig(out_dir / "retrieval_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_latency(rows, out_dir):
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    specs = [
        ("index_time_s", "Indexing time", "Seconds"),
        ("avg_query_ms", "Retrieval latency per query", "Milliseconds"),
    ]
    fig, axes = plt.subplots(1, len(specs), figsize=(4.5 * len(specs), 4.0))
    fig.patch.set_facecolor(WHITE)

    x = np.arange(len(datasets))
    for ax, (key, title, ylabel) in zip(axes, specs):
        style_axis(ax)
        for i, model in enumerate(models):
            vals = [next(r[key] for r in rows if r["dataset"] == d and r["model"] == model) for d in datasets]
            bars = ax.bar(x + (i - 0.5) * WIDTH, vals, WIDTH, color=MODEL_COLORS.get(model, BROWN))
            label_bars(ax, bars, "{:.1f}")
        ax.set_title(title, color=BLACK, fontweight="bold")
        ax.set_ylabel(ylabel, color=BLACK)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.margins(y=0.12)
    model_legend(fig, models)
    fig.tight_layout()
    fig.savefig(out_dir / "latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_similarity_separation(rows, out_dir):
    subset = [r for r in rows if r["avg_unanswerable_score"] is not None]
    if not subset:
        return
    datasets = list(dict.fromkeys(r["dataset"] for r in subset))
    x = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=(max(5.5, 2.2 * len(subset)), 4.0))
    fig.patch.set_facecolor(WHITE)
    style_axis(ax)

    for xi, r in zip(x, subset):
        color = MODEL_COLORS.get(r["model"], BROWN)
        solid = ax.bar(xi - WIDTH / 2, r["avg_answerable_score"], WIDTH, color=color)
        hatched = ax.bar(xi + WIDTH / 2, r["avg_unanswerable_score"], WIDTH, facecolor=WHITE, edgecolor=color, hatch="///", linewidth=1.2)
        label_bars(ax, list(solid) + list(hatched), "{:.2f}")
    ax.axhline(0.30, color=BLACK, linestyle="--", linewidth=1.2)

    ax.set_title(f"Top-1 cosine similarity on {', '.join(datasets)}", color=BLACK, fontweight="bold")
    ax.set_ylabel("Mean cosine similarity", color=BLACK)
    ax.set_xticks(x)
    ax.set_xticklabels([r["model"] for r in subset])
    ax.set_ylim(0, 1.0)
    handles = [
        Patch(facecolor="#888888", label="Answerable"),
        Patch(facecolor=WHITE, edgecolor="#888888", hatch="///", label="Unanswerable"),
        plt.Line2D([], [], color=BLACK, linestyle="--", label="Threshold (0.30)"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "similarity_separation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots(rows, out_dir):
    out = Path(out_dir)
    plot_retrieval(rows, out)
    plot_latency(rows, out)
    plot_similarity_separation(rows, out)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent / "results"
    data = json.loads((results_dir / "results.json").read_text(encoding="utf-8"))
    generate_plots(data, results_dir)
