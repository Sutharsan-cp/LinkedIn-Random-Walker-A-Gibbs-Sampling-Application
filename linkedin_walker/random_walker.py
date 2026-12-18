"""Uniform random walks and observed-label visit frequencies."""

from collections import defaultdict

import networkx as nx
import numpy as np

from . import config


class RandomWalker:
    """
    Performs random walks on a graph and accumulates neighborhood statistics
    used to inform Gibbs Sampling conditionals.
    """

    def __init__(
        self,
        G: nx.Graph,
        walk_length: int = config.WALK_LENGTH,
        num_walks: int = config.NUM_WALKS,
        seed: int = config.RANDOM_SEED,
    ):
        self.G = G
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.rng = np.random.default_rng(seed)

        # visit_counts[node][neighbor] = #times neighbor visited from node
        self.visit_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        # label_visit_counts[node][label] = #times a node of <label> was visited from node
        self.label_visit_counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    # ── Public API ──────────────────────────────────────────────────────────

    def run_walks(self, observed_labels: dict[int, int]) -> None:
        """
        Runs `num_walks` walks of length `walk_length` from every node.
        Accumulates visit counts for use by the Gibbs sampler.
        """
        nodes = list(self.G.nodes())

        for start_node in nodes:
            for _ in range(self.num_walks):
                walk = self._simple_walk(start_node)
                # Record which labels were encountered (skip start node itself)
                for visited in walk[1:]:
                    self.visit_counts[start_node][visited] += 1
                    if visited in observed_labels:
                        lbl = observed_labels[visited]
                        self.label_visit_counts[start_node][lbl] += 1

    def get_label_visit_probs(
        self,
        node: int,
        num_labels: int,
        smoothing: float = config.SMOOTHING,
    ) -> np.ndarray:
        """
        Returns a probability distribution over labels for `node`
        based on which label-bearing nodes were encountered during walks.
        Uses Laplace smoothing to avoid zero probabilities.
        """
        counts = np.array(
            [self.label_visit_counts[node].get(label, 0) for label in range(num_labels)],
            dtype=float,
        )
        counts += smoothing  # Laplace smoothing
        return counts / counts.sum()

    # ── Walk Implementations ─────────────────────────────────────────────────

    def _simple_walk(self, start: int) -> list[int]:
        """Uniform random walk: at each step, move to a uniformly random neighbor."""
        path = [start]
        current = start
        for _ in range(self.walk_length - 1):
            neighbors = list(self.G.neighbors(current))
            if not neighbors:
                break
            current = int(self.rng.choice(neighbors))
            path.append(current)
        return path

    def sample_walk_sequence(self, start: int) -> list[int]:
        """Public helper: returns a single walk sequence starting from `start`."""
        return self._simple_walk(start)

    def most_visited_neighbors(self, node: int, top_k: int = 5) -> list[tuple[int, int]]:
        """Returns top-k most visited neighbors from `node` during walks."""
        counts = self.visit_counts[node]
        return sorted(counts.items(), key=lambda x: -x[1])[:top_k]
