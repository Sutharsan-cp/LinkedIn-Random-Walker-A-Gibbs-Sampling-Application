"""Compare methods on identical stratified masks of one synthetic graph."""
import csv
from collections import Counter
from statistics import mean

from graph.dataset import mask_labels
from graph.graph_builder import build_linkedin_graph
from propagation.label_propagation import LabelPropagation
from sampling.gibbs_sampler import GibbsSampler
from sampling.random_walker import RandomWalker
from utils.metrics import compute_accuracy


def evaluate(graph, labels, seed):
    observed, _, hidden = mask_labels(graph, labels, seed=seed)
    if not hidden:
        raise ValueError("Evaluation needs at least one hidden node")
    majority = Counter(observed.values()).most_common(1)[0][0]
    walker = RandomWalker(graph, seed=seed)
    walker.run_walks(observed)
    sampler = GibbsSampler(graph, observed, hidden, walker=walker,
                           ground_truth=labels, seed=seed)
    predictions = {
        "majority": dict.fromkeys(hidden, majority),
        "propagation": LabelPropagation(graph, observed, hidden).run(),
        "gibbs": sampler.run(),
    }
    scores = {}
    for method, result in predictions.items():
        if not set(hidden).issubset(result):
            raise ValueError(f"{method} did not classify every hidden node")
        scores[method] = compute_accuracy(result, labels, hidden)
    return {"seed": seed, "hidden": len(hidden), **scores}


if __name__ == "__main__":
    graph, labels = build_linkedin_graph(seed=42)
    rows = [evaluate(graph, labels, seed) for seed in (7, 21, 42)]
    with open("benchmark.csv", "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for method in ("majority", "propagation", "gibbs"):
        print(f"{method}: {mean(row[method] for row in rows):.2%}")
