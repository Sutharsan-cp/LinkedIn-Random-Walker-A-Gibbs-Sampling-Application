"""Render reports to PNG bytes without sharing files between sessions."""

from io import BytesIO
from threading import Lock

import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure

from . import config
from .metrics import compute_confusion_matrix
from .simulation import Result

# Matplotlib uses shared font and rendering state across Streamlit threads.
_render_lock = Lock()

# Professional colour palette (one per community)
PALETTE = [
    "#4C72B0",  # Blue       – Software Engineer
    "#DD8452",  # Orange     – Data Scientist
    "#55A868",  # Green      – Product Manager
    "#C44E52",  # Red        – UX Designer
    "#8172B3",  # Purple     – Business Analyst
]


def _png(fig: Figure) -> bytes:
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=config.FIGURE_DPI,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    return buffer.getvalue()


def _get_node_colors(G: nx.Graph, labels: dict[int, int]) -> list:
    """Maps label indices to colours."""
    colors = []
    for node in G.nodes():
        lbl = labels.get(node, -1)
        if lbl == -1:
            colors.append("#CCCCCC")
        else:
            colors.append(PALETTE[lbl % len(PALETTE)])
    return colors


def _label_legend(label_names: list[str]) -> list[mpatches.Patch]:
    return [
        mpatches.Patch(color=PALETTE[i % len(PALETTE)], label=label_names[i])
        for i in range(len(label_names))
    ]


def plot_graph(
    G: nx.Graph,
    labels: dict[int, int],
    title: str,
    pos,
    label_names: list[str] = config.COMMUNITY_LABELS,
) -> bytes:
    """Draws the graph with nodes coloured by label."""
    fig = Figure(figsize=(14, 10))
    ax = fig.subplots()
    ax.set_facecolor("#0D0D0D")
    fig.patch.set_facecolor("#0D0D0D")

    colors = _get_node_colors(G, labels)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.08, edge_color="white", width=0.4)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=colors, node_size=55, linewidths=0.5, edgecolors="white"
    )

    ax.legend(
        handles=_label_legend(label_names),
        loc="upper left",
        framealpha=0.3,
        facecolor="#1A1A2E",
        labelcolor="white",
        fontsize=9,
        title="Community",
        title_fontsize=9,
    )
    ax.set_title(title, color="white", fontsize=14, pad=12, fontweight="bold")
    ax.axis("off")

    fig.tight_layout()
    return _png(fig)


def plot_convergence(curve: list[float], burn_in: int = config.BURN_IN) -> bytes:
    """Plots Gibbs label-change rate over iterations."""
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    x = list(range(1, len(curve) + 1))
    ax.plot(x, curve, color="#4C72B0", lw=1.8, label="Label-change rate")
    ax.axvline(burn_in, color="#DD8452", linestyle="--", lw=1.2, label=f"Burn-in ({burn_in})")
    ax.axhline(0.05, color="#55A868", linestyle=":", lw=1.2, label="5% threshold")
    ax.fill_between(x, curve, alpha=0.15, color="#4C72B0")

    ax.set_xlabel("Iteration", color="white")
    ax.set_ylabel("Label-change rate", color="white")
    ax.set_title("Gibbs Sampler Convergence", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(framealpha=0.3, facecolor="#1A1A2E", labelcolor="white", fontsize=9)

    fig.tight_layout()
    return _png(fig)


def plot_accuracy_comparison(
    gibbs_acc: float,
    lp_acc: float,
) -> bytes:
    """Bar chart comparing Gibbs vs Label Propagation accuracy."""
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    methods = ["Gibbs Sampling\n(MCMC)", "Label Propagation\n(Baseline)"]
    accs = [gibbs_acc * 100, lp_acc * 100]
    colors = ["#4C72B0", "#DD8452"]

    bars = ax.bar(methods, accs, color=colors, width=0.45, edgecolor="#333", linewidth=1.2)
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{acc:.1f}%",
            ha="center",
            color="white",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)", color="white")
    ax.set_title(
        "Method Comparison: Gibbs vs Label Propagation",
        color="white",
        fontsize=13,
        fontweight="bold",
    )
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.axhline(100, color="#555", linestyle="--", lw=0.8)

    fig.tight_layout()
    return _png(fig)


def plot_degree_distribution(G: nx.Graph) -> bytes:
    """Histogram of node degree distribution."""
    degrees = [d for _, d in G.degree()]
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    ax.set_facecolor("#0D1117")
    fig.patch.set_facecolor("#0D1117")

    ax.hist(degrees, bins=30, color="#4C72B0", edgecolor="#1A1A2E", alpha=0.85)
    ax.axvline(
        np.mean(degrees),
        color="#DD8452",
        linestyle="--",
        lw=1.5,
        label=f"Mean degree = {np.mean(degrees):.1f}",
    )
    ax.set_xlabel("Degree", color="white")
    ax.set_ylabel("Count", color="white")
    ax.set_title(
        "Degree Distribution of LinkedIn Graph", color="white", fontsize=13, fontweight="bold"
    )
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.legend(framealpha=0.3, facecolor="#1A1A2E", labelcolor="white", fontsize=9)

    fig.tight_layout()
    return _png(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    label_names: list[str] = config.COMMUNITY_LABELS,
) -> bytes:
    """Seaborn heatmap of confusion matrix."""
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    fig.patch.set_facecolor("#0D1117")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[label[:10] for label in label_names],
        yticklabels=[label[:10] for label in label_names],
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(
        "Gibbs Sampler – Confusion Matrix", color="white", fontsize=13, fontweight="bold", pad=12
    )
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("True", color="white")
    ax.tick_params(colors="white", labelsize=8)
    ax.set_facecolor("#0D1117")

    fig.tight_layout()
    return _png(fig)


def plot_posterior_distributions(
    posterior: dict[int, np.ndarray],
    nodes_sample: list[int],
    label_names: list[str] = config.COMMUNITY_LABELS,
) -> bytes:
    """Bar charts of posterior label distributions for a few nodes."""
    n = min(len(nodes_sample), 6)
    fig = Figure(figsize=(4 * n, 4))
    axes = fig.subplots(
        1,
        n,
    )
    fig.patch.set_facecolor("#0D1117")
    if n == 1:
        axes = [axes]

    for ax, node in zip(axes, nodes_sample[:n]):
        probs = posterior[node]
        names = [label[:8] for label in label_names]
        colors = PALETTE[: len(names)]
        ax.bar(names, probs, color=colors, edgecolor="#1A1A2E")
        ax.set_title(f"Node {node}", color="white", fontsize=9)
        ax.tick_params(colors="white", labelsize=7)
        ax.set_ylabel("P(label)", color="white")
        ax.set_facecolor("#0D1117")
        ax.spines[:].set_color("#333")
        for tick in ax.get_xticklabels():
            tick.set_rotation(30)

    fig.suptitle(
        "Posterior Label Distributions (Gibbs)", color="white", fontsize=12, fontweight="bold"
    )
    fig.tight_layout()
    return _png(fig)


def plot_diagnostics(diagnostics: dict, burn_in: int = config.BURN_IN) -> bytes:
    """
    Plots advanced MCMC diagnostics:
      1. Log-Pseudo-Likelihood (Model Fit)
      2. Accuracy vs Ground Truth
      3. Mean Posterior Entropy (Confidence)
      4. MAP Stability
    """
    fig = Figure(figsize=(15, 10))
    axes = fig.subplots(
        2,
        2,
    )
    fig.patch.set_facecolor("#0D1117")

    iters = diagnostics["iteration"]

    # 1. Log-Likelihood
    ax = axes[0, 0]
    ax.set_facecolor("#0D1117")
    ax.plot(iters, diagnostics["log_likelihood"], color="#4C72B0", lw=1.5)
    ax.set_title("Log-Pseudo-Likelihood (Higher is Better)", color="white", fontsize=12)
    ax.set_ylabel("Log-Likelihood", color="white")

    # 2. Accuracy
    ax = axes[0, 1]
    ax.set_facecolor("#0D1117")
    ax.plot(iters, np.array(diagnostics["accuracy"]) * 100, color="#55A868", lw=1.5)
    ax.set_title("Inference Accuracy vs Iteration", color="white", fontsize=12)
    ax.set_ylabel("Accuracy (%)", color="white")
    ax.set_ylim(0, 105)

    # 3. Mean Entropy
    ax = axes[1, 0]
    ax.set_facecolor("#0D1117")
    ax.plot(iters, diagnostics["mean_entropy"], color="#C44E52", lw=1.5)
    ax.set_title("Mean Posterior Entropy (Lower is Better)", color="white", fontsize=12)
    ax.set_ylabel("Bits", color="white")
    ax.set_xlabel("Iteration", color="white")

    # 4. MAP Stability
    ax = axes[1, 1]
    ax.set_facecolor("#0D1117")
    ax.plot(iters, np.array(diagnostics["map_stability"]) * 100, color="#8172B3", lw=1.5)
    ax.set_title("MAP Label Stability", color="white", fontsize=12)
    ax.set_ylabel("Stable Nodes (%)", color="white")
    ax.set_xlabel("Iteration", color="white")

    # Common formatting
    for ax in axes.flat:
        ax.axvline(burn_in, color="#DD8452", linestyle="--", alpha=0.6, label="Burn-in")
        ax.tick_params(colors="white", labelsize=9)
        ax.spines[:].set_color("#333")
        ax.grid(alpha=0.1, color="white")
        ax.legend(framealpha=0.3, facecolor="#1A1A2E", labelcolor="white", fontsize=8)

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.suptitle(
        "Advanced MCMC Convergence Diagnostics", color="white", fontsize=16, fontweight="bold"
    )

    return _png(fig)


def render_charts(run: Result, *, full: bool = False) -> dict[str, bytes]:
    """Reuse the same coordinates for every network view of this run."""
    pos = nx.spring_layout(run.graph, seed=config.RANDOM_SEED, k=0.6)
    cm = compute_confusion_matrix(run.gibbs, run.truth, run.hidden)
    with _render_lock:
        charts = {
            "graph_true": plot_graph(run.graph, run.truth, "True Community Labels", pos),
            "graph_gibbs": plot_graph(
                run.graph, run.observed | run.gibbs, "Gibbs Sampler Predicted Labels", pos
            ),
            "confusion_matrix": plot_confusion_matrix(cm),
            "degree_distribution": plot_degree_distribution(run.graph),
            "diagnostics": plot_diagnostics(run.diagnostics, run.burn_in),
        }
        if full:
            charts.update(
                graph_lp=plot_graph(
                    run.graph,
                    run.observed | run.propagation,
                    "Label Propagation Predicted Labels",
                    pos,
                ),
                convergence=plot_convergence(run.diagnostics["change_rate"], run.burn_in),
                accuracy_comparison=plot_accuracy_comparison(
                    run.gibbs_accuracy, run.propagation_accuracy
                ),
                posterior_distributions=plot_posterior_distributions(run.posterior, run.hidden[:6]),
            )
    return charts
