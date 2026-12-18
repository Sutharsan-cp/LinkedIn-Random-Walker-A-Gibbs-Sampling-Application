"""Generate the full simulation report and save its charts."""

from argparse import ArgumentParser
from pathlib import Path

from linkedin_walker import config
from linkedin_walker.dataset import graph_statistics
from linkedin_walker.metrics import compute_classification_report, convergence_stats
from linkedin_walker.simulation import Settings, simulate
from linkedin_walker.visualizer import render_charts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(config.OUTPUT_DIR))
    args = parser.parse_args()
    run = simulate(Settings())
    stats = graph_statistics(run.graph, run.truth)
    changes = convergence_stats(run.diagnostics["change_rate"])
    print(f"Graph: {stats['num_nodes']} nodes, {stats['num_edges']} edges")
    print(f"Homophily index: {stats['homophily_index']:.4f}")
    print(f"Known: {len(run.observed)}, hidden: {len(run.hidden)}")
    print(f"Gibbs sampler accuracy: {run.gibbs_accuracy:.2%}")
    print(f"Label propagation accuracy: {run.propagation_accuracy:.2%}")
    print(
        f"Label change rate: {changes['initial_change_rate']:.2%} to {changes['final_change_rate']:.2%}"
    )
    print(compute_classification_report(run.gibbs, run.truth, run.hidden))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in render_charts(run, full=True).items():
        (args.output_dir / f"{name}.png").write_bytes(data)
    print(f"Charts saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
