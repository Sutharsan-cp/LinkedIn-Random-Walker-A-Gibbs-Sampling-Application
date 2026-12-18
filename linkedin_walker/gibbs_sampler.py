"""
linkedin_walker/gibbs_sampler.py
=========================
Core Gibbs Sampling (MCMC) engine for label inference on the LinkedIn graph.

Algorithm
---------
Given:
  - Graph G = (V, E)
  - Observed labels: Y_obs  (subset of nodes)
  - Unknown:         Y_unk  (remaining nodes to infer)

Gibbs Sampling iterates:
  For t in 1..T:
    For each unknown node i (in random order):
      Sample  label_i ~ P(label_i | labels of neighbors of i)

Conditional distribution (homophily prior):
  P(l | N(i)) ∝ count(neighbors with label l) + smoothing

After burn-in, the mode (most frequent sample) is taken as final label.

Walk-enhanced variant:
  Combines immediate neighbor counts with random-walk visit statistics
  for a richer neighborhood signal.
"""

import networkx as nx
import numpy as np

from . import config
from .random_walker import RandomWalker


class GibbsSampler:
    """
    Gibbs Sampler for label propagation on a homophilic graph.

    Parameters
    ----------
    G                : NetworkX graph with 'true_label' attributes
    observed_labels  : dict {node -> label} for seed/known nodes
    unknown_nodes    : list of nodes to infer
    num_labels       : number of distinct community labels
    walker           : optional pre-run RandomWalker for walk statistics
    """

    def __init__(
        self,
        G: nx.Graph,
        observed_labels: dict[int, int],
        unknown_nodes: list[int],
        num_labels: int = config.NUM_COMMUNITIES,
        iterations: int = config.GIBBS_ITERATIONS,
        burn_in: int = config.BURN_IN,
        smoothing: float = config.SMOOTHING,
        walker: RandomWalker | None = None,
        ground_truth: dict[int, int] | None = None,
        seed: int = config.RANDOM_SEED,
    ):
        if not 0 <= burn_in < iterations:
            raise ValueError("Burn-in must leave at least one sample")
        self.G = G
        self.observed_labels = dict(observed_labels)
        self.unknown_nodes = unknown_nodes
        self.num_labels = num_labels
        self.iterations = iterations
        self.burn_in = burn_in
        self.smoothing = smoothing
        self.walker = walker
        self.ground_truth = ground_truth
        self.rng = np.random.default_rng(seed)

        # Current label state (Bootstrapped initially)
        self.current_labels: dict[int, int] = dict(observed_labels)
        for node in unknown_nodes:
            self.current_labels[node] = self._bootstrap_node(node)

        # Posterior sample counts (Phase 4)
        self.sample_counts: dict[int, np.ndarray] = {
            node: np.zeros(num_labels, dtype=int) for node in unknown_nodes
        }

        # Diagnostics (Phase 5/6 extension)
        self.diagnostics = {
            "iteration": [],
            "log_likelihood": [],
            "accuracy": [],
            "mean_entropy": [],
            "change_rate": [],
            "map_stability": [],
        }
        self._prev_map_labels = {}

    # ── Public API ──────────────────────────────────────────────────────────

    def run(self) -> dict[int, int]:
        """
        Runs the Gibbs Sampling loop.

        Returns
        -------
        predicted_labels : dict {unknown_node -> inferred_label}
        """

        for iteration in range(1, self.iterations + 1):
            if iteration == self.burn_in + 1:
                self._prev_map_labels = self.current_labels.copy()
            order = list(self.unknown_nodes)
            self.rng.shuffle(order)
            changes = 0
            for node in order:
                sampled = self._sample_conditional(node)
                changes += sampled != self.current_labels[node]
                self.current_labels[node] = sampled
                if iteration > self.burn_in:
                    self.sample_counts[node][sampled] += 1
            self._record_diagnostics(iteration, changes)

        # Extract predicted labels for return
        predicted = {node: int(np.argmax(self.sample_counts[node])) for node in self.unknown_nodes}
        # Final convergence summary (using compatibility with original API)
        self.convergence_curve = self.diagnostics["change_rate"]
        return predicted

    def get_posterior_distribution(self, node: int) -> np.ndarray:
        """Returns normalised posterior label distribution for a node."""
        counts = self.sample_counts[node].astype(float)
        total = counts.sum()
        return counts / total if total > 0 else np.ones(self.num_labels) / self.num_labels

    # ── Private Helpers ──────────────────────────────────────────────────────

    def _bootstrap_node(self, node: int) -> int:
        """
        Initial bootstrapping using only observed neighbors.
        If no observed neighbors, assign a random label.
        """
        counts = np.full(self.num_labels, self.smoothing)
        for neighbor in self.G.neighbors(node):
            if neighbor in self.observed_labels:
                lbl = self.observed_labels[neighbor]
                counts[lbl] += 1.0

        probs = counts / counts.sum()
        return int(self.rng.choice(self.num_labels, p=probs))

    def _sample_conditional(self, node: int) -> int:
        """
        Samples label_i ~ P(label_i | labels of neighbors).
        f(a_i) implementation.
        """
        probs = self._neighbor_label_probs(node)

        if self.walker is not None:
            walk_probs = self.walker.get_label_visit_probs(node, self.num_labels, self.smoothing)
            # Geometric mean combination
            probs = np.sqrt(probs * walk_probs)
            probs /= probs.sum()

        return int(self.rng.choice(self.num_labels, p=probs))

    def _neighbor_label_probs(self, node: int) -> np.ndarray:
        """
        Computes conditional P(label | neighbors).
        This acts as f(a_i) in the user requirements.
        """
        counts = np.full(self.num_labels, self.smoothing)
        for neighbor in self.G.neighbors(node):
            lbl = self.current_labels.get(neighbor)
            if lbl is not None:
                counts[lbl] += 1.0
        return counts / counts.sum()

    # ── Diagnostic Helpers ───────────────────────────────────────────────────

    def _record_diagnostics(self, iteration: int, changes: int):
        """Records MCMC metrics. Note: label-change rate is unreliable due to label switching."""
        self.diagnostics["iteration"].append(iteration)
        self.diagnostics["change_rate"].append(changes / len(self.unknown_nodes))

        # 1. Log-Pseudo-Likelihood: sum_i log P(y_i | neighbors)
        log_pl = 0.0
        for node in self.unknown_nodes:
            probs = self._neighbor_label_probs(node)
            log_pl += np.log(max(probs[self.current_labels[node]], 1e-10))
        self.diagnostics["log_likelihood"].append(log_pl)

        # 2. Accuracy Tracking (with knowledge of ground truth)
        if self.ground_truth:
            correct = sum(
                1 for n in self.unknown_nodes if self.current_labels[n] == self.ground_truth[n]
            )
            self.diagnostics["accuracy"].append(correct / len(self.unknown_nodes))
        else:
            self.diagnostics["accuracy"].append(0.0)

        # 3. Mean Posterior Entropy
        # For iterations after burn-in, we use sample_counts to estimate posterior
        if iteration > self.burn_in:
            entropies = []
            for node in self.unknown_nodes:
                p = self.get_posterior_distribution(node)
                # Shanon entropy: -sum p log p
                ent = -np.sum(p * np.log2(p + 1e-10))
                entropies.append(ent)
            self.diagnostics["mean_entropy"].append(np.mean(entropies))
        else:
            # During burn-in, entropy is not well-defined from samples
            self.diagnostics["mean_entropy"].append(np.log2(self.num_labels))

        # 4. MAP Stability: Fraction of nodes whose MAP label hasn't changed
        stable = 0
        for node in self.unknown_nodes:
            if iteration > self.burn_in:
                new_map = int(np.argmax(self.sample_counts[node]))
            else:
                new_map = self.current_labels[node]

            if new_map == self._prev_map_labels.get(node):
                stable += 1
            self._prev_map_labels[node] = new_map
        self.diagnostics["map_stability"].append(stable / len(self.unknown_nodes))
