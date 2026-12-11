# When Does Reward Shaping Help or Hurt?

An empirical study of distance-based reward shaping for tabular Q-learning
in GridWorld mazes, developed for INF8250AE - Reinforcement Learning.

**Authors:** Axel Marhold, David Kazuo Takeda, and João Paulo Ribeiro Pereira.

## Research question

How does distance-based reward shaping affect Q-learning in mazes with
different obstacles? We compare four conditions:

1. No shaping (baseline).
2. Naive progress reward based on Manhattan distance.
3. Potential-based reward shaping (PBRS) using Manhattan distance.
4. PBRS using shortest-path distance around walls.

The experiments use an open maze and three dead-end layouts, with 20 seeds per
condition and 20,000 training transitions per run. At checkpoints, agents are
evaluated using a greedy policy and the original task reward.

## Main findings

- In the dead-end layouts, naive shaping and Manhattan PBRS had zero final
  greedy-evaluation success at all tested scales.
- This does **not** mean that the agents never reached the goal during
  exploratory training.
- Shortest-path PBRS achieved high evaluation success across the tested
  layouts. It uses knowledge of the maze walls, which may not be available in
  other tasks.

See the [report](report/report.tex) for the full methods, results, figures,
and limitations.

## Repository contents

| Path | Description |
| --- | --- |
| [gridworld.py](gridworld.py), [gym_env.py](gym_env.py) | GridWorld, shaping rewards, and Gymnasium interface. |
| [experiment.py](experiment.py) | Training and greedy-policy evaluation. |
| [analysis.py](analysis.py) | Seed-level summaries, bootstrap intervals, and comparison plots. |
| [plots.py](plots.py) | Learning curves, maze layouts, and heatmaps. |
| [final_results/](final_results/) | Main experiment results and generated figures. |
| [low_scale_results/](low_scale_results/) | Results for the two smallest shaping scales. |
| [analysis_results/](analysis_results/) | Combined summaries and analysis figures. |
| [report/](report/) and [report_figures/](report_figures/) | LaTeX report and copies of its figures. |

## Setup

Install Python and the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the experiments

Run the following commands from the repository root. Full experiments can take
substantially longer than building the report. The output directories below
already contain results; rerunning the commands writes results to those paths.

Run the two scale batches and combine their results:

```bash
python experiment.py --depths 0 2 6 10 --scales 0.01 0.1 1.0 --seeds 20 --steps 20000 --checkpoint 1000 --eval-episodes 10 --max-steps 250 --gamma 0.99 --alpha 0.1 --out final_results
python experiment.py --depths 0 2 6 10 --scales 0.0001 0.001 --seeds 20 --steps 20000 --checkpoint 1000 --eval-episodes 10 --max-steps 250 --gamma 0.99 --alpha 0.1 --out low_scale_results
python analysis.py --results final_results low_scale_results --out analysis_results
```

The analysis removes overlapping baseline runs and computes seed-bootstrap
summaries in `analysis_results/`.

To generate the maze layouts, the 20-seed visitation heatmap, and the
depth-10 training and evaluation curves:

```bash
python plots.py --results final_results --depth 10 --scale 0.1 --heatmap-seeds 20 --report-figures-only
python plots.py --results final_results --depth 10 --scale 0.1
```

The visitation heatmap requires the snapshots from all 20 seeds in
`final_results/`. Only seed-0 snapshots are tracked in Git, so rerun the main
experiment first to regenerate the others. The report searches
`report_figures/` before the result directories; update the corresponding
copies there if regenerated figures should appear in the PDF.

## Report PDF

GitHub Actions compiles [report/report.tex](report/report.tex) on every push,
on pull requests targeting `main`, and when manually dispatched. To download
the PDF, open the relevant run under **Actions** and download the
`project-report-pdf` artifact.

To build locally, install a LaTeX distribution with the packages used by the
report, then run these commands from the repository root:

```bash
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report report/report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report report/report.tex
```

## Tests

```bash
python -m unittest test_gridworld.py
```
