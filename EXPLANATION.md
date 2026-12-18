# How LinkedIn Random Walker works

## The experiment

Imagine a graph of 300 people with five professions, each assigned to 60
people. Every pair in the same profession has a 30% chance of connecting.
For pairs from different professions the probability is 2%. This tendency
to connect within a group is called **homophily**. The graph is generated
by a stochastic block model. No LinkedIn accounts or personal data are used.

With the default seed and [reference dependencies](constraints-benchmark.txt),
2,626 of the 3,363 edges join people with the same profession. The simulation
reveals 12 job titles per community, leaving 240 people to classify. At other
settings, the number revealed per community is rounded down with a minimum
of one. The graph generator knows the true labels. The inference rules can
use only revealed labels, connections and their own current estimates.

## Walks and Gibbs sampling

1. Start a series of random walks from each person. Each step chooses a
   neighbor uniformly. A walk stops at an isolated node. Count visits to
   people whose job titles are revealed, excluding the starting position.
2. Initialize each hidden job by sampling from the distribution of observed
   neighbors' titles, adding one count per profession. Without observed
   neighbors this distribution is uniform.
3. Visit hidden people in a new random order on each iteration. Compute two
   smoothed distributions over professions. One uses the current labels of
   direct neighbors. The other uses the fixed walk counts. For each profession,
   take the square root of the product of its two probabilities. Normalize
   these weights, draw a label and update it immediately.
4. Discard the burn-in iterations. For each person choose the most frequent
   retained label. Ties go to the lowest label index. The default run retains
   150 of 200 draws. At the dashboard minimum of 50 iterations, it retains 25.

The diagnostics chart shows accuracy for individual draws. The final score
uses the per-person vote over retained draws. Entropy describes how spread
out those votes are. Before sampling begins the chart uses maximum entropy
as a placeholder. The change rate alone cannot establish convergence.

## Baselines

**Label propagation** starts with each revealed profession fixed and an
equal weight for each possible hidden profession. Each round mixes the
average neighbor weights (85%) with the starting weights (15%). Revealed
rows are reset after every round. The algorithm stops after 100 rounds or
when the largest absolute change falls below 0.000001. The largest final
weight determines each prediction.

**Majority vote** assigns every hidden person the most frequent revealed
profession. In the balanced default split every profession ties, so any
one constant choice scores 20%.

## Reading the results

The reference CLI run correctly classifies 206 of 240 hidden people with
Gibbs sampling and 240 of 240 with label propagation. The network was
designed to have distinct communities. Lowering the within-group probability
toward the across-group probability makes the graph less informative.

The [benchmark](benchmark.csv) keeps the network fixed while varying the
label mask, random walks and Gibbs draws. To measure variation across
networks, generate a separate graph for each graph seed and compare both
methods on identical masks within each graph.
