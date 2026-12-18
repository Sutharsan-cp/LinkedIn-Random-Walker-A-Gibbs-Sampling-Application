"""Compare methods on identical stratified masks of one synthetic graph."""

import csv
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

from linkedin_walker.graph_builder import build_linkedin_graph
from linkedin_walker.metrics import compute_accuracy
from linkedin_walker.simulation import Settings, infer


def evaluate(graph, labels, seed):
    run = infer(graph, labels, Settings(seed=seed))
    majority = Counter(run.observed.values()).most_common(1)[0][0]
    return {
        "seed": seed,
        "hidden": len(run.hidden),
        "majority": compute_accuracy(dict.fromkeys(run.hidden, majority), labels, run.hidden),
        "propagation": run.propagation_accuracy,
        "gibbs": run.gibbs_accuracy,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark.csv"))
    args = parser.parse_args()
    graph, labels = build_linkedin_graph(seed=42)
    rows = [evaluate(graph, labels, seed) for seed in (7, 21, 42)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for method in ("majority", "propagation", "gibbs"):
        print(f"{method}: {mean(row[method] for row in rows):.2%}")


if __name__ == "__main__":
    main()
