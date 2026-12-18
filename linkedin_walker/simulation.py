"""Shared inference workflow. Callers own rendering, caching and file output."""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from . import config
from .dataset import mask_labels
from .gibbs_sampler import GibbsSampler
from .graph_builder import build_linkedin_graph
from .label_propagation import LabelPropagation
from .metrics import compute_accuracy
from .random_walker import RandomWalker


@dataclass(frozen=True)
class Settings:
    num_nodes: int = config.NUM_NODES
    known_fraction: float = config.KNOWN_LABEL_FRACTION
    p_in: float = config.P_IN
    p_out: float = config.P_OUT
    iterations: int = config.GIBBS_ITERATIONS
    burn_in: int = config.BURN_IN
    walk_length: int = config.WALK_LENGTH
    num_walks: int = config.NUM_WALKS
    seed: int = config.RANDOM_SEED

    def __post_init__(self):
        if self.num_nodes <= config.NUM_COMMUNITIES or not 0 < self.known_fraction < 1:
            raise ValueError("Provide enough nodes for both observed and hidden labels")
        if not (0 <= self.p_in <= 1 and 0 <= self.p_out <= 1):
            raise ValueError("Edge probabilities must lie in [0, 1]")
        if not 0 <= self.burn_in < self.iterations:
            raise ValueError("Burn-in must leave at least one sample")
        if self.walk_length < 1 or self.num_walks < 1:
            raise ValueError("Walk length and count must be positive")


@dataclass
class Result:
    graph: nx.Graph
    truth: dict[int, int]
    observed: dict[int, int]
    hidden: list[int]
    gibbs: dict[int, int]
    propagation: dict[int, int]
    diagnostics: dict[str, list]
    posterior: dict[int, np.ndarray]
    burn_in: int

    @property
    def gibbs_accuracy(self) -> float:
        return compute_accuracy(self.gibbs, self.truth, self.hidden)

    @property
    def propagation_accuracy(self) -> float:
        return compute_accuracy(self.propagation, self.truth, self.hidden)


def simulate(settings: Settings) -> Result:
    graph, labels = build_linkedin_graph(
        num_nodes=settings.num_nodes,
        p_in=settings.p_in,
        p_out=settings.p_out,
        seed=settings.seed,
    )
    return infer(graph, labels, settings)


def infer(graph: nx.Graph, labels: dict[int, int], settings: Settings) -> Result:
    """Run both methods on the same mask without mutating a supplied benchmark graph."""
    graph = graph.copy()
    observed, _, hidden = mask_labels(graph, labels, settings.known_fraction, settings.seed)
    if not hidden:
        raise ValueError("Evaluation needs at least one hidden node")
    walker = RandomWalker(graph, settings.walk_length, settings.num_walks, settings.seed)
    walker.run_walks(observed)
    sampler = GibbsSampler(
        graph,
        observed,
        hidden,
        walker=walker,
        iterations=settings.iterations,
        burn_in=settings.burn_in,
        ground_truth=labels,
        seed=settings.seed,
    )
    gibbs = sampler.run()
    propagation = LabelPropagation(graph, observed, hidden).run()
    if gibbs.keys() != set(hidden) or propagation.keys() != set(hidden):
        raise ValueError("Predictions must cover exactly the hidden nodes")
    return Result(
        graph=graph,
        truth=labels,
        observed=observed,
        hidden=hidden,
        gibbs=gibbs,
        propagation=propagation,
        diagnostics=sampler.diagnostics,
        posterior={node: sampler.get_posterior_distribution(node) for node in hidden},
        burn_in=settings.burn_in,
    )
