import unittest
from dataclasses import replace

import networkx as nx
import numpy as np

from benchmark import evaluate
from linkedin_walker.gibbs_sampler import GibbsSampler
from linkedin_walker.graph_builder import build_linkedin_graph
from linkedin_walker.metrics import compute_confusion_matrix
from linkedin_walker.simulation import Settings, infer, simulate

SMALL = Settings(num_nodes=20, iterations=8, burn_in=3, walk_length=4, num_walks=3)


class SimulationTests(unittest.TestCase):
    def test_original_predictions(self):
        # Captured on the pre-refactor code at aa5b340.
        # Hold topology and neighbor order fixed across NetworkX generators.
        graph = nx.Graph()
        graph.add_nodes_from(range(20))
        graph.add_edges_from(
            [
                (0, 2),
                (0, 3),
                (1, 2),
                (4, 6),
                (4, 7),
                (6, 7),
                (6, 10),
                (6, 14),
                (8, 9),
                (9, 10),
                (9, 11),
                (10, 14),
                (16, 17),
                (16, 18),
                (16, 19),
                (17, 18),
                (17, 19),
                (18, 19),
            ]
        )
        result = infer(graph, {node: node // 4 for node in graph}, SMALL)
        self.assertEqual(result.hidden, [1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 14, 15, 16, 18, 19])
        self.assertEqual(
            [result.gibbs[n] for n in result.hidden], [2, 2, 0, 4, 0, 1, 1, 4, 2, 2, 1, 4, 4, 4, 0]
        )
        self.assertEqual(
            [result.propagation[n] for n in result.hidden],
            [0, 0, 0, 1, 0, 1, 2, 2, 2, 0, 2, 0, 4, 4, 4],
        )

    def test_mask_and_metrics(self):
        run = simulate(SMALL)
        self.assertFalse(set(run.observed).intersection(run.hidden))
        self.assertEqual(run.observed.keys() | set(run.hidden), set(run.graph))
        self.assertEqual(run.gibbs.keys(), set(run.hidden))
        cm = compute_confusion_matrix(run.gibbs, run.truth, run.hidden)
        self.assertEqual(cm.sum(), len(run.hidden))
        self.assertAlmostEqual(cm.trace() / cm.sum(), run.gibbs_accuracy)
        for node, probs in run.posterior.items():
            self.assertAlmostEqual(probs.sum(), 1.0)
            self.assertEqual(probs.argmax(), run.gibbs[node])

    def test_isolation_and_reproducibility(self):
        graph, labels = build_linkedin_graph(num_nodes=20)
        first = infer(graph, labels, SMALL)
        infer(graph, labels, replace(SMALL, seed=7, known_fraction=0.5))
        again = infer(graph, labels, SMALL)
        self.assertFalse(any(nx.get_node_attributes(graph, "observed").values()))
        self.assertEqual(first.gibbs, again.gibbs)
        self.assertEqual(first.diagnostics, again.diagnostics)

    def test_truth_only_affects_diagnostics(self):
        graph = nx.path_graph(4)

        def sample(truth):
            sampler = GibbsSampler(
                graph,
                {0: 0, 3: 1},
                [1, 2],
                num_labels=2,
                iterations=12,
                burn_in=4,
                ground_truth=truth,
            )
            sampler.run()
            return sampler.sample_counts

        a, b = sample({1: 0, 2: 1}), sample({1: 1, 2: 0})
        for node in a:
            np.testing.assert_array_equal(a[node], b[node])
            self.assertEqual(a[node].sum(), 8)

    def test_isolated_nodes_and_one_retained_draw(self):
        result = simulate(replace(SMALL, p_in=0, p_out=0, iterations=4))
        self.assertEqual(result.graph.number_of_edges(), 0)
        self.assertEqual(result.diagnostics["iteration"], [1, 2, 3, 4])
        self.assertTrue(all(probs.max() == 1 for probs in result.posterior.values()))

    def test_benchmark_scores_hidden_nodes_only(self):
        graph = nx.empty_graph(10)
        labels = {node: node // 2 for node in graph}
        row = evaluate(graph, labels, seed=7)
        self.assertEqual(row["hidden"], 5)
        self.assertEqual(row["seed"], 7)
        self.assertAlmostEqual(row["majority"], 0.2)
        self.assertAlmostEqual(row["propagation"], 0.2)
        self.assertTrue(0 <= row["gibbs"] <= 1)

    def test_invalid_inputs(self):
        for options in (
            {"iterations": 3},
            {"known_fraction": 1},
            {"p_out": -0.1},
            {"num_walks": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(SMALL, **options)
