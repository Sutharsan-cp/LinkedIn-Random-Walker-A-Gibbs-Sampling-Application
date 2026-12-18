# LinkedIn Random Walker

How much can a network of connections tell us about people's professions? This
project simulates five professional communities, hides a subset of job titles
and compares Gibbs sampling with label propagation. All profiles are synthetic.

![A simulated network colored by profession](docs/graph_true.png)

## Run locally

Use Python 3.10 or later. To reproduce the numbers below, use Python 3.13
and the [benchmark constraints](constraints-benchmark.txt). Run these commands
from the repository root.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on macOS and Linux. Then run

```sh
python -m pip install -e .
python -m streamlit run app.py
```

For the reference environment, replace the install command with
`python -m pip install -c constraints-benchmark.txt -e .` in a fresh Python 3.13
environment. The package reads dependencies from [requirements.txt](requirements.txt).

Open the local address printed by Streamlit and choose **Run Simulation**.
Try setting both connection probabilities to 0.10. That removes the preference
for connecting within the same profession.

## Choose a run

| Command | Walks per person × length | Result |
| --- | --- | --- |
| `python -m streamlit run app.py` | 10 × 20 | Interactive comparison and five charts |
| `python main.py` | 100 × 50 | Classification report and nine PNGs in `outputs/` |
| `python benchmark.py` | 100 × 50 | Three splits and mean scores, overwriting `benchmark.csv` |

Use `python main.py --output-dir outputs/report` or
`python benchmark.py --output outputs/repeat.csv` to keep a separate run.
The dashboard caches scores and charts together in memory. It never reads
the CLI output directory.

## Reference results

The default CLI run with Python 3.13.2 and the pinned dependencies generated
300 people and 3,363 connections. Of those connections, 78.09% were within
a profession. The experiment revealed 60 labels and scored the remaining 240.

| Method | CLI seed 42 | Mean over seeds 7, 21 and 42 |
| --- | ---: | ---: |
| Most frequent revealed label | 20.00% | 20.00% |
| Label propagation | 100.00% | 100.00% |
| Gibbs posterior mode | 85.83% | 88.06% |

![CLI comparison on the 240 hidden labels](docs/accuracy_comparison.png)

The benchmark holds the graph fixed and changes the mask and sampling seed.
See the [per-seed CSV](benchmark.csv). The dashboard's shorter walks can
produce a different score. NetworkX versions can also generate different
edges from the same seed. This graph has strong community structure, so
these scores do not predict accuracy on real people.

## Architecture

The three entry points share [simulation.py](linkedin_walker/simulation.py).
`simulate(Settings(...))` generates a graph. `infer(graph, labels, settings)`
accepts an existing graph for controlled comparisons. Both return a `Result`
containing predictions, diagnostics and posterior probabilities.

| Responsibility | Modules in `linkedin_walker/` |
| --- | --- |
| Defaults, network generation and label masks | `config.py`, `graph_builder.py`, `dataset.py` |
| Walks and inference | `random_walker.py`, `gibbs_sampler.py`, `label_propagation.py` |
| Evaluation and chart rendering | `metrics.py`, `visualizer.py` |

The import paths now start with `linkedin_walker`. For example, use
`from linkedin_walker.random_walker import RandomWalker`. The scripts at the
root remain the application entry points. See [the algorithm guide](EXPLANATION.md)
for masking, sampling, diagnostics and limitations.

## Development

```sh
python -m pip install ruff==0.17.8
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

[GitHub Actions](.github/workflows/ci.yml) checks installation and tests on
Python 3.10 and 3.13. The Python 3.13 reference job also checks formatting,
lint and the full CLI chart export. The regression test uses a fixed graph
to isolate algorithm changes from changes in graph generation.

Developed for Semester 6 Artificial Intelligence.
