"""Exploratory development-only test of observable cloud-support features.

Ranks already-executed candidates, leaving the entire test object out of training.
This is not a closed-loop M3 experiment or a final evaluation.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np


def features(row, support=False, patch=False):
    ds, dv = 100 * float(row['dstar_pred']), 100 * float(row['d_vis'])
    x = [ds, dv, dv / max(ds, .1), float(row['p_hold']), float(row['score']),
         float(row['approach_deg']), 100 * float(row['width']), 100 * float(row['depth'])]
    if support:
        left, right = (int(row['n_pts_cloud_left']), int(row['n_pts_cloud_right']))
        # These are visibility indicators, not actual contact forces or patch size.
        x += [np.log1p(min(left, right)), np.log1p(max(left, right)),
              float(min(left, right) < 12)]
    if patch:
        left, right = int(row['patch_cells_left']), int(row['patch_cells_right'])
        x += [min(left, right), max(left, right), float(row['patch_mirrored'] == 'True')]
    return x


def fit_predict(train, labels, test, penalty=1.0):
    mean, std = train.mean(axis=0), train.std(axis=0) + 1e-9
    x = np.column_stack([np.ones(len(train)), (train - mean) / std])
    xt = np.column_stack([np.ones(len(test)), (test - mean) / std])
    w = np.zeros(x.shape[1])
    reg = np.diag([0.0] + [penalty] * (x.shape[1] - 1))
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        grad = x.T @ (p - labels) + reg @ w
        hess = x.T @ ((p * (1 - p))[:, None] * x) + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1 / (1 + np.exp(-np.clip(xt @ w, -40, 40)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features', default='results/b0_m045_v2/candidates_features.csv')
    ap.add_argument('--scenes', default='results/b0_m045_v2/candidates.csv')
    ap.add_argument('--patch', action='store_true', help='also compare cloud-predicted contact-cell features')
    args = ap.parse_args()
    with open(args.features, newline='') as f:
        rows = list(csv.DictReader(f))
    with open(args.scenes, newline='') as f:
        scenes = {r['tag'] for r in csv.DictReader(f)}
    if any(int(r['seed']) not in range(6) for r in rows):
        raise ValueError('Development seeds 0-5 only; do not tune on fresh or final scenes.')
    objects = np.array([r['name'] for r in rows])
    y = np.array([r['success'] == 'True' for r in rows], dtype=float)
    print(f'{len(scenes)} development scenes, {len(rows)} executed candidates, {len(set(objects))} objects')
    variants = [('M2 baseline', False, False), ('M2 + cloud support', True, False)]
    if args.patch:
        variants.append(('M2 + predicted patch', False, True))
    for label, support, patch in variants:
        x = np.array([features(r, support, patch) for r in rows], dtype=float)
        scores = np.zeros(len(rows))
        for name in sorted(set(objects)):
            train = objects != name
            scores[~train] = fit_predict(x[train], y[train], x[~train])
        by_scene = defaultdict(list)
        for row, score in zip(rows, scores):
            by_scene[row['tag']].append((float(score), -int(row['cand']), row['success'] == 'True'))
        selected = {tag: max(candidates)[2] for tag, candidates in by_scene.items()}
        n_ok = sum(selected.get(tag, False) for tag in scenes)
        print(f'{label}: {n_ok}/{len(scenes)} = {100*n_ok/len(scenes):.1f}%')
    print('Exploratory candidate replay only; no new grasps, retry, timing, or final-set validation.')


if __name__ == '__main__':
    main()
