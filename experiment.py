import argparse
import csv
import json
from pathlib import Path
import numpy as np
from gridworld import GridWorld, METHODS, shaping_bonus


def greedy(q, rng):
    return int(rng.choice(np.flatnonzero(q == q.max())))


def evaluate(q, depth, noise, seed, episodes, max_steps):
    world = GridWorld(depth, noise)
    rng = np.random.default_rng(seed)
    world.reset(seed + 1)
    successes, lengths, revisits = [], [], []
    visits = np.zeros(world.n_states, dtype=int)

    for _ in range(episodes):
        state, _ = world.reset()
        seen = {state}
        visits[state] += 1
        repeats = 0

        for t in range(1, max_steps+1):
            state, _, done, _, _ = world.step(greedy(q[state], rng))
            repeats += int(state in seen)
            seen.add(state)
            visits[state] += 1

            if done:
                break

        successes.append(int(done))
        lengths.append(t if done else np.nan)
        revisits.append(repeats/t)

    return dict(success_rate=float(np.mean(successes)),
                mean_success_steps=float(np.nanmean(lengths)) if any(successes) else float('nan'),
                revisit_rate=float(np.mean(revisits)),
                optimal_steps=world.distances[world.start]), visits


def train(depth, method, scale, noise, seed, args):
    world = GridWorld(depth, noise)

    if args.backend == 'gymnasium':
        from gym_env import MazeEnv, RewardShaping
        env = RewardShaping(MazeEnv(depth, noise), method, args.gamma, scale)
        world = env.unwrapped.world
    else:
        env = world

    rng = np.random.default_rng(seed)
    q = np.zeros((world.n_states, 4))
    state, _ = env.reset(seed=seed+100000)
    elapsed, window_goals = 0, 0
    window_start = 0
    records = []

    for step in range(1, args.steps+1):
        epsilon = max(0.05, 1.0 - 0.95 * step / max(1, args.steps * 0.7))
        action = int(rng.integers(4)) if rng.random() < epsilon else greedy(q[state], rng)
        nxt, reward, done, _, info = env.step(action)
        base = info['base_reward'] if args.backend == 'gymnasium' else reward

        if args.backend == 'core':
            reward += shaping_bonus(world, state, nxt, method, args.gamma, scale)

        target = reward + (0.0 if done else args.gamma * q[nxt].max())
        q[state, action] += args.alpha * (target - q[state, action])
        window_goals += base
        elapsed += 1
        state = nxt

        if done or elapsed >= args.max_steps:
            state, _ = env.reset()
            elapsed = 0
        if step % args.checkpoint == 0 or step == args.steps:
            metrics, visits = evaluate(q, depth, 0.0, seed+200000+step,
                                       args.eval_episodes, args.max_steps)
            records.append(dict(depth=depth, method=method, scale=scale, noise=noise,
                                seed=seed, step=step,
                                train_return_rate=window_goals/(step-window_start), **metrics))
            window_start, window_goals = step, 0

    return records, q, visits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--depths', nargs='+', type=int, default=[0, 2, 6, 10])
    p.add_argument('--scales', nargs='+', type=float, default=[0.01, 0.1, 1.0])
    p.add_argument('--noise', nargs='+', type=float, default=[0.0])
    p.add_argument('--seeds', type=int, default=20)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--checkpoint', type=int, default=1000)
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--max-steps', type=int, default=250)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--alpha', type=float, default=0.1)
    p.add_argument('--backend', choices=['gymnasium', 'core'], default='gymnasium')
    p.add_argument('--out', default='results')
    args = p.parse_args()

    if min(args.seeds, args.steps, args.checkpoint, args.eval_episodes, args.max_steps) <= 0:
        p.error('counts must be positive')
    if not 0 < args.gamma < 1 or not 0 < args.alpha <= 1 or min(args.scales) < 0:
        p.error('require 0 < gamma < 1, 0 < alpha <= 1, and nonnegative scales')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))

    with (out/'metrics.csv').open('w', newline='') as f:
        writer = None

        for depth in args.depths:
            for noise in args.noise:
                for method in METHODS:
                    for scale in ([0.0] if method == 'none' else args.scales):
                        for seed in range(args.seeds):
                            rows, q, visits = train(depth, method, scale, noise, seed, args)

                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                                writer.writeheader()

                            writer.writerows(rows)
                            f.flush()
                            np.savez_compressed(out/f'd{depth}_{method}_c{scale}_n{noise}_s{seed}.npz', q=q, visits=visits)

                        print(f'Finished depth={depth}, noise={noise}, {method}, scale={scale}', flush=True)

if __name__ == '__main__':
    main()