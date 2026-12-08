import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

LABELS = {'none': 'No shaping', 'naive': 'Naive',
          'pbrs_manhattan': 'Manhattan PBRS', 'pbrs_shortest': 'Shortest-path PBRS'}
METRICS = ('mean_checkpoint_success', 'mean_train_return_rate', 'final_success',
           'final_revisit', 'final_success_steps', 'final_path_excess')


def load_results(paths):
    rows = {}
    configs = []
    for path in paths:
        with (path / 'config.json').open() as f:
            configs.append(json.load(f))

        with (path / 'metrics.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                row = {k: (v if k == 'method' else float(v)) for k, v in row.items()}
                key = tuple(row[k] for k in ('depth', 'method', 'scale', 'noise', 'seed', 'step'))
                
                if key in rows:
                    if not all(row[k] == rows[key][k] or
                               (isinstance(row[k], float) and np.isnan(row[k]) and np.isnan(rows[key][k]))
                               for k in row):
                        raise ValueError(f'Conflicting duplicate: {key}')
                rows[key] = row

    for key in ('steps', 'checkpoint', 'seeds', 'eval_episodes', 'max_steps', 'gamma', 'alpha', 'backend'):
        if any(c[key] != configs[0][key] for c in configs):
            raise ValueError(f'Incompatible configs: {key}')
        
    return rows, configs[0]


def seed_metrics(rows, config):
    runs = defaultdict(list)

    for key, row in rows.items():
        runs[key[:-1]].append(row)

    groups = defaultdict(dict)
    expected = sorted(set(range(config['checkpoint'], config['steps'] + 1, config['checkpoint'])) | {config['steps']})

    for (*group, seed), records in runs.items():
        records.sort(key=lambda r: r['step'])

        if [r['step'] for r in records] != expected:
            raise ValueError(f'Missing checkpoints: {group}, {seed}')
        
        last = records[-1]
        weights = np.diff([0] + expected)

        groups[tuple(group)][int(seed)] = dict(
            mean_checkpoint_success=np.mean([r['success_rate'] for r in records]),
            mean_train_return_rate=np.average([r['train_return_rate'] for r in records], weights=weights),
            final_success=last['success_rate'], final_revisit=last['revisit_rate'],
            final_success_steps=last['mean_success_steps'],
            final_path_excess=last['mean_success_steps'] - last['optimal_steps'])
        
    for group, seeds in groups.items():
        if set(seeds) != set(range(config['seeds'])):
            raise ValueError(f'Missing seeds: {group}')
        
    return groups


def estimate(values, rng, n_boot):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if not len(values):
        return dict(n=0, mean=np.nan, ci_low=np.nan, ci_high=np.nan)
    
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])

    return dict(n=len(values), mean=values.mean(), ci_low=lo, ci_high=hi)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(summary, out):
    for noise in sorted({r['noise'] for r in summary}):
        for metric in ('mean_checkpoint_success', 'mean_train_return_rate', 'final_success', 'final_revisit'):
            for depth in sorted({r['depth'] for r in summary}):
                data = [r for r in summary if r['noise'] == noise and r['depth'] == depth and r['metric'] == metric]

                if not data:
                    continue

                fig, ax = plt.subplots(figsize=(7, 4.2))
                baseline = next(r for r in data if r['method'] == 'none')
                ax.axhline(baseline['mean'], linestyle='--', color='gray', label=LABELS['none'])
                ax.axhspan(baseline['ci_low'], baseline['ci_high'], color='gray', alpha=.12)

                for method in LABELS:
                    if method == 'none':
                        continue

                    subset = sorted((r for r in data if r['method'] == method), key=lambda r: r['scale'])

                    if not subset:
                        continue

                    x, y, lo, hi = ([r[k] for r in subset] for k in ('scale', 'mean', 'ci_low', 'ci_high'))
                    ax.plot(x, y, marker='o', label=LABELS[method])
                    ax.fill_between(x, lo, hi, alpha=.14)

                ax.set_xscale('log')
                ax.set(xlabel='Shaping strength (c)', ylabel=metric.replace('_', ' '), title=f'Dead-end depth = {int(depth)}, noise = {noise:g}')

                if metric != 'mean_train_return_rate':
                    ax.set_ylim(-.03, 1.03)

                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out / f'{metric}_d{int(depth)}_n{noise:g}.png', dpi=180)
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('analysis_results'))
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()

    if args.bootstrap < 100:
        parser.error('Use at least 100 bootstrap replicates')

    rows, config = load_results(args.results)
    groups = seed_metrics(rows, config)
    rng = np.random.default_rng(2026)
    summary, contrasts = [], []

    for (depth, method, scale, noise), seeds in sorted(groups.items()):
        base = groups[(depth, 'none', 0., noise)]
        metadata = dict(depth=int(depth), method=method, scale=scale, noise=noise)

        for metric in METRICS:
            values = [seeds[s][metric] for s in sorted(seeds)]
            summary.append(dict(**metadata, metric=metric, **estimate(values, rng, args.bootstrap)))

            if method != 'none':
                if metric in ('final_success_steps', 'final_path_excess'):
                    continue

                diff = [seeds[s][metric] - base[s][metric] for s in sorted(seeds)]
                contrasts.append(dict(**metadata, metric=metric, **estimate(diff, rng, args.bootstrap)))
                
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'summary.csv', summary)
    write_csv(args.out / 'paired_vs_baseline.csv', contrasts)
    plot_summary(summary, args.out)
    print(f'Analyzed {len(rows)} unique checkpoints, {sum(map(len, groups.values()))} runs, {len(groups)} conditions.')
    print(f'Saved summary, paired differences and plots in {args.out}')
    print('CIs: descriptive pointwise 95% percentile bootstrap, resampling independent training seeds.')
    print('Path length is conditional on success; n=0 means undefined, not zero steps.')


if __name__ == '__main__':
    main()