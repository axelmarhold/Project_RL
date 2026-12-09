import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from gridworld import GridWorld


def plot_layouts(folder):
    depths = (0, 2, 6, 10)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('0.45')

    for ax, depth in zip(axes.flat, depths):
        world = GridWorld(depth)
        grid = np.zeros((world.rows, world.cols), dtype=float)

        for r, c in world.walls:
            grid[r, c] = np.nan

        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, interpolation='none')
        ax.text(world.start[1], world.start[0], 'S', ha='center', va='center',
                color='white', weight='bold')
        ax.text(world.goal[1], world.goal[0], 'G', ha='center', va='center',
                color='white', weight='bold')
        ax.set_title(f'Dead-end depth k = {depth}')
        ax.set_xticks([])
        ax.set_yticks([])

    fig.savefig(folder/'maze_layouts.png', dpi=180)
    plt.close(fig)


def plot_visitation_comparison(folder, depth, scale, noise, seed_count):
    methods = (
        ('none', 0.0, 'No shaping'),
        ('naive', scale, 'Naive progress'),
        ('pbrs_manhattan', scale, 'Manhattan PBRS'),
        ('pbrs_shortest', scale, 'Shortest-path PBRS'),
    )
    world = GridWorld(depth, noise)
    maps = []

    for method, method_scale, label in methods:
        seed_visits = []

        for seed in range(seed_count):
            path = folder/f'd{depth}_{method}_c{method_scale}_n{noise}_s{seed}.npz'

            if not path.exists():
                raise FileNotFoundError(f'Missing visitation data: {path}')

            with np.load(path) as data:
                visits = data['visits'].astype(float)

            if visits.shape != (world.n_states,):
                raise ValueError(f'Unexpected visits shape in {path}: {visits.shape}')

            seed_visits.append(visits)

        values = np.log1p(np.mean(seed_visits, axis=0).reshape(world.rows, world.cols))

        for r, c in world.walls:
            values[r, c] = np.nan

        maps.append((label, values))

    vmax = max(float(np.nanmax(values)) for _, values in maps)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('0.45')
    fig, axes = plt.subplots(1, len(maps), figsize=(14, 4), constrained_layout=True)
    image = None

    for ax, (label, values) in zip(axes, maps):
        image = ax.imshow(values, cmap=cmap, vmin=0, vmax=vmax, interpolation='none')
        ax.text(world.start[1], world.start[0], 'S', ha='center', va='center',
                color='white', weight='bold')
        ax.text(world.goal[1], world.goal[0], 'G', ha='center', va='center',
                color='white', weight='bold')
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(image, ax=axes, label='log(1 + mean cell visits)')
    fig.suptitle(f'Mean final greedy-evaluation visits, depth {depth}, {seed_count} seeds')
    fig.savefig(folder/f'visitation_heatmaps_d{depth}_n{noise}.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', default='results')
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--scale', type=float, default=0.1)
    p.add_argument('--noise', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--heatmap-seeds', type=int, default=20)
    p.add_argument('--report-figures-only', action='store_true')
    args = p.parse_args()

    if args.heatmap_seeds <= 0:
        p.error('--heatmap-seeds must be positive')

    folder = Path(args.results)

    if args.report_figures_only:
        plot_layouts(folder)
        plot_visitation_comparison(folder, args.depth, args.scale, args.noise,
                                   args.heatmap_seeds)
        return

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

    plot_layouts(folder)
    plot_visitation_comparison(folder, args.depth, args.scale, args.noise,
                               args.heatmap_seeds)


if __name__ == '__main__':
    main()
