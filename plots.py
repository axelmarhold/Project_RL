import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from gridworld import GridWorld


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', default='results')
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--scale', type=float, default=0.1)
    p.add_argument('--noise', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    folder = Path(args.results)
    groups = defaultdict(lambda: defaultdict(list))

    with (folder/'metrics.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['depth']) != args.depth or float(row['noise']) != args.noise:
                continue

            method = row['method']

            if method != 'none' and float(row['scale']) != args.scale:
                continue

            for metric in ('success_rate', 'train_return_rate', 'revisit_rate'):
                groups[(method, metric)][int(row['step'])].append(float(row[metric]))

    if not groups:
        raise ValueError('No matching configurations; check depth/scale/noise')
    
    for metric in ('success_rate', 'train_return_rate', 'revisit_rate'):
        fig, ax = plt.subplots(figsize=(8, 5))

        for (method, name), data in groups.items():
            if name != metric:
                continue

            x = sorted(data)
            mean = np.array([np.mean(data[t]) for t in x])
            ci = np.array([1.96*np.std(data[t], ddof=1)/np.sqrt(len(data[t])) if len(data[t]) > 1 else np.nan for t in x])
            ax.plot(x, mean, label=method)

            if np.isfinite(ci).any():
                low, high = np.clip(mean-ci, 0, 1), np.clip(mean+ci, 0, 1)
                ax.fill_between(x, low, high, alpha=0.15)

        ax.set(xlabel='Training environment steps', ylabel=metric.replace('_', ' '),
               title=f'Depth {args.depth}, scale {args.scale}, noise {args.noise}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder/f'{metric}_d{args.depth}_c{args.scale}_n{args.noise}.png', dpi=160)
        plt.close(fig)

    world = GridWorld(args.depth, args.noise)

    for method, name in groups:
        if name != 'success_rate':
            continue

        scale = 0.0 if method == 'none' else args.scale
        path = folder/f'd{args.depth}_{method}_c{scale}_n{args.noise}_s{args.seed}.npz'

        if not path.exists():
            continue

        with np.load(path) as data:
            maps = {'value': data['q'].max(axis=1), 'visits': data['visits'].astype(float)}

        for name, values in maps.items():
            arr = values.reshape(world.rows, world.cols).copy()

            for r,c in world.walls:
                arr[r,c] = np.nan

            fig, ax = plt.subplots(figsize=(8, 4))
            cmap = plt.get_cmap('viridis').copy()
            cmap.set_bad('gray')
            im = ax.imshow(arr, cmap=cmap)

            for label, (r,c) in [('S', world.start), ('G', world.goal)]:
                ax.text(c,r,label,ha='center',va='center',color='white',weight='bold')
                
            ax.set_title(f'{method}: {name} (seed {args.seed})')
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(folder/f'{name}_{path.stem}.png', dpi=160)
            plt.close(fig)

if __name__ == '__main__':
    main()
