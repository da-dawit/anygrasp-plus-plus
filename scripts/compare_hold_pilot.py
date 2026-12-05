"""Compare paired M3 development JSONL runs; exploratory, not a final statistical test."""
import argparse
import json
import statistics


def load(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = {r['tag']: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f'{path}: duplicate trial tags')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('first')
    ap.add_argument('second')
    args = ap.parse_args()
    a, b = load(args.first), load(args.second)
    tags = sorted(a.keys() & b.keys())
    if not tags or a.keys() != b.keys():
        raise ValueError('Runs must contain the same nonempty set of scene tags')
    for tag in tags:
        x, y = a[tag], b[tag]
        if (not x.get('noise_group') or x.get('noise_group') != y.get('noise_group')
                or x['policy'] != y['policy'] or x['mass_kg'] != y['mass_kg']):
            raise ValueError(f'{tag}: policy, mass, or nonempty paired noise group differs')
    for label, rows in [('first', a), ('second', b)]:
        errors = sum(r.get('outcome') == 'error' for r in rows.values())
        times = [float(r['sim_elapsed_s']) for r in rows.values() if 'sim_elapsed_s' in r]
        print(f"{label}: {sum(bool(r.get('success')) for r in rows.values())}/{len(rows)} successes; "
              f"{errors} execution errors; {len(times)} simulated times; "
              f"mean simulated seconds {statistics.mean(times):.2f}" if times else
              f'{label}: no simulated timing available; {errors} execution errors')
    print('paired success changes:',
          sum(bool(b[t].get('success')) and not bool(a[t].get('success')) for t in tags), 'improved,',
          sum(bool(a[t].get('success')) and not bool(b[t].get('success')) for t in tags), 'worsened')
    print('Development pilot only; simulated time excludes detector and planning latency. '
          'Do not interpret as a final confidence interval or throughput result.')


if __name__ == '__main__':
    main()
