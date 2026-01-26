import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def _read_csv(path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def _to_float(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or y.size == 0:
        return y
    window = min(window, y.size)
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode='same')


def _load_run(run_dir: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    train_path = os.path.join(run_dir, 'eval_logs', 'train_metrics.csv')
    eval_path = os.path.join(run_dir, 'eval_logs', 'eval_metrics.csv')

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"train_metrics.csv not found: {train_path}")
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"eval_metrics.csv not found: {eval_path}")

    train_rows = _read_csv(train_path)
    eval_rows = _read_csv(eval_path)

    train = {
        'episode': np.array([int(r['episode']) for r in train_rows], dtype=int),
        'episode_reward': np.array([_to_float(r.get('episode_reward', '0')) for r in train_rows], dtype=float),
        'episode_steps': np.array([_to_float(r.get('episode_steps', '0')) for r in train_rows], dtype=float),
        'avg_speed': np.array([_to_float(r.get('avg_speed', '0')) for r in train_rows], dtype=float),
        'avg_drfi': np.array([_to_float(r.get('avg_drfi', '0')) for r in train_rows], dtype=float),
        'collision': np.array([_to_float(r.get('collision', '0')) for r in train_rows], dtype=float),
    }

    ev = {
        'episode': np.array([int(r['episode']) for r in eval_rows], dtype=int),
        'eval_reward_mean': np.array([_to_float(r.get('eval_reward_mean', '0')) for r in eval_rows], dtype=float),
        'eval_reward_std': np.array([_to_float(r.get('eval_reward_std', '0')) for r in eval_rows], dtype=float),
        'eval_avg_drfi': np.array([_to_float(r.get('eval_avg_drfi', '0')) for r in eval_rows], dtype=float),
        'eval_collision_rate': np.array([_to_float(r.get('eval_collision_rate', '0')) for r in eval_rows], dtype=float),
    }

    return train, ev


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, help='results/<time> run dirs, e.g. ./results/Jan_26_01_00_00')
    parser.add_argument('--labels', nargs='*', default=None, help='labels for runs (same length as runs)')
    parser.add_argument('--smooth', type=int, default=50, help='moving average window for training curves')
    parser.add_argument('--out', type=str, default='', help='optional output png path')
    args = parser.parse_args()

    labels = args.labels
    if labels is None or len(labels) == 0:
        labels = [os.path.basename(os.path.normpath(r)) for r in args.runs]
    if len(labels) != len(args.runs):
        raise ValueError('len(labels) must equal len(runs)')

    runs_data = []
    for r in args.runs:
        train, ev = _load_run(r)
        runs_data.append((train, ev))

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

    ax = axes[0, 0]
    for (train, _), label in zip(runs_data, labels):
        y = _moving_average(train['episode_reward'], args.smooth)
        ax.plot(train['episode'], y, label=label)
    ax.set_title('Training Episode Reward (smoothed)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.legend()

    ax = axes[0, 1]
    for (train, _), label in zip(runs_data, labels):
        y = _moving_average(train['avg_drfi'], args.smooth)
        ax.plot(train['episode'], y, label=label)
    ax.set_title('Training Avg DRFI (smoothed)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Avg DRFI')
    ax.legend()

    ax = axes[1, 0]
    for (train, _), label in zip(runs_data, labels):
        y = _moving_average(train['collision'], args.smooth)
        ax.plot(train['episode'], y, label=label)
    ax.set_title('Training Collision (rolling mean)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Collision (0/1)')
    ax.legend()

    ax = axes[1, 1]
    for (_, ev), label in zip(runs_data, labels):
        ax.errorbar(ev['episode'], ev['eval_reward_mean'], yerr=ev['eval_reward_std'], label=label, capsize=3)
    ax.set_title('Evaluation Reward (mean ± std)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Eval Reward')
    ax.legend()

    ax = axes[2, 0]
    for (_, ev), label in zip(runs_data, labels):
        ax.plot(ev['episode'], ev['eval_avg_drfi'], label=label)
    ax.set_title('Evaluation Avg DRFI')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Eval Avg DRFI')
    ax.legend()

    ax = axes[2, 1]
    for (_, ev), label in zip(runs_data, labels):
        ax.plot(ev['episode'], ev['eval_collision_rate'], label=label)
    ax.set_title('Evaluation Collision Rate')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Eval Collision Rate')
    ax.legend()

    if args.out:
        fig.savefig(args.out, dpi=200)
    else:
        plt.show()


if __name__ == '__main__':
    main()
