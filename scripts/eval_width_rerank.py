"""Score frozen development M2 on executed shape-width candidates; exploratory diagnostic only."""
import argparse
import csv
from collections import defaultdict

import numpy as np
from m2_learn import design, fit_logistic


def predict(training, labels, rows, holdout):
    train_x, test_x = design(training), design(rows)
    scores = np.zeros(len(rows))
    if holdout:
        objects = np.array([row['name'] for row in rows])
        train_objects = np.array([row['name'] for row in training])
        for name in sorted(set(objects)):
            train_mask, test_mask = train_objects != name, objects == name
            model, _ = fit_logistic(train_x[train_mask], labels[train_mask])
            scores[test_mask] = model(test_x[test_mask])
    else:
        model, _ = fit_logistic(train_x, labels)
        scores = model(test_x)
    return scores


def pick_success(rows, scores, scenes):
    by = defaultdict(list)
    for row, score in zip(rows, scores):
        by[row['tag']].append((float(score), -int(row['cand']), row))
    selected = {t: max(by[t], key=lambda x: (x[0], x[1]))[2]['success'] == 'True' if by.get(t) else False
                for t in scenes}
    return by, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', required=True, help='original scanned-object development candidate features')
    p.add_argument('--features', required=True, help='newly executed width-adapted candidate features')
    p.add_argument('--scenes', required=True, help='all executed candidate rows, including no-grasp scenes')
    p.add_argument('--baseline', help='optional paired original-B0 trials CSV')
    p.add_argument('--holdout-object', action='store_true', help='fit without the object being evaluated')
    p.add_argument('--compare-features', help='executed unmodified candidates on the same scenes')
    a = p.parse_args()
    with open(a.train, newline='') as f:
        training = list(csv.DictReader(f))
    with open(a.features, newline='') as f:
        features = list(csv.DictReader(f))
    with open(a.scenes, newline='') as f:
        scenes = {row['tag'] for row in csv.DictReader(f)}
    if not training or not features or not scenes:
        raise ValueError('training, feature and scene inputs must all be nonempty')
    if any(int(row['seed']) not in range(6) for row in training):
        raise ValueError('training must use development seeds 0-5')
    y = np.array([row['success'] == 'True' for row in training], dtype=float)
    scores = predict(training, y, features, a.holdout_object)
    by, selected = pick_success(features, scores, scenes)
    first = [min(by[t], key=lambda x: int(x[2]['cand']))[2]['success'] == 'True' for t in scenes if by.get(t)]
    oracle = [any(x[2]['success'] == 'True' for x in by.get(t, [])) for t in scenes]
    print(f'{len(scenes)} scenes, {len(features)} executed candidates')
    print(f'width-adapted first: {sum(first)}/{len(scenes)}')
    print(f'{"object-held-out" if a.holdout_object else "frozen scanned-object"} M2 ranking: '
          f'{sum(selected.values())}/{len(scenes)}')
    print(f'best already-executed candidate (oracle): {sum(oracle)}/{len(scenes)}')
    if a.baseline:
        with open(a.baseline, newline='') as f:
            baseline = {row['tag']: row for row in csv.DictReader(f) if row['tag'] in scenes}
        if set(baseline) != scenes:
            raise ValueError('baseline must contain the exact same scene tags')
        gains = sum(selected[t] and baseline[t]['success'] != 'True' for t in scenes)
        losses = sum(not selected[t] and baseline[t]['success'] == 'True' for t in scenes)
        print(f'vs original B0: {gains} improved, {losses} worsened')
    if a.compare_features:
        with open(a.compare_features, newline='') as f:
            unmodified = list(csv.DictReader(f))
        if not unmodified or not {r['tag'] for r in unmodified}.issubset(scenes):
            raise ValueError('unmodified features must be nonempty and belong to the same scenes')
        original_by, reference = pick_success(unmodified, predict(training, y, unmodified, a.holdout_object), scenes)
        print(f'unmodified M2 ranking: {sum(reference.values())}/{len(scenes)}; '
              f'{sum(selected[t] and not reference[t] for t in scenes)} improved, '
              f'{sum(reference[t] and not selected[t] for t in scenes)} worsened with width adaptation')
        union = {t: original_by.get(t, []) + by.get(t, []) for t in scenes}
        combined = {t: max(union[t], key=lambda x: (x[0], x[1]))[2]['success'] == 'True' if union[t] else False
                    for t in scenes}
        union_oracle = sum(any(x[2]['success'] == 'True' for x in union[t]) for t in scenes)
        print(f'combined candidate M2 ranking: {sum(combined.values())}/{len(scenes)}; '
              f'{sum(combined[t] and not reference[t] for t in scenes)} improved, '
              f'{sum(reference[t] and not combined[t] for t in scenes)} worsened vs unmodified M2')
        print(f'best of both executed candidate sets (oracle): {union_oracle}/{len(scenes)}')
    print('Exploratory counterfactual replay; not a closed-loop retry or a final generalization result.')


if __name__ == '__main__':
    main()
