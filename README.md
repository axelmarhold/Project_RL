# Project_RL

## Building the report PDF

GitHub Actions compiles `report/report.tex` on every push, on pull requests
targeting `main`, and when manually dispatched. To download the generated PDF,
open the workflow run under the repository's **Actions** tab and download the
`project-report-pdf` artifact.

## Reproducing the experiments

From the repository root, install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the two scale batches and combine their results:

```powershell
python experiment.py --depths 0 2 6 10 --scales 0.01 0.1 1.0 --seeds 20 --steps 20000 --checkpoint 1000 --eval-episodes 10 --max-steps 250 --gamma 0.99 --alpha 0.1 --out final_results
python experiment.py --depths 0 2 6 10 --scales 0.0001 0.001 --seeds 20 --steps 20000 --checkpoint 1000 --eval-episodes 10 --max-steps 250 --gamma 0.99 --alpha 0.1 --out low_scale_results
python analysis.py --results final_results low_scale_results --out analysis_results
python plots.py --results final_results --depth 10 --scale 0.1 --heatmap-seeds 20 --report-figures-only
```

The experiment batches use the same fixed hyperparameters and save their
outputs separately. `analysis.py` removes overlapping baseline runs and
computes the seed-bootstrap summaries. The plotting command generates the
report's maze-layout figure and visitation heatmaps averaged over all 20
seeds, with one shared color scale across the four methods. Re-running all
experiments takes substantially longer than building the report PDF.
