"""Render two paired shape-diagnostic examples; outcomes are checked against saved trial records.

Run with B0_MASS=0.45, GSO_MODELS pointing to generated shape models, MUJOCO_GL=egl, and output directories
with the original and width-adapted scene/cache files. This is an illustrative candidate replay, not M3.
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path
import subprocess

import run_b0 as B
from render_plain import Film, ffmpeg

# One improvement and one failure, selected from the already completed diagnostic; no success rate is implied.
EXAMPLES = [('box_slim__s0__k0', 2), ('box_slim__s0__k2', 3)]


def render_one(args):
    trial, run, candidate, label, destination = args
    film = Film(str(destination), label)
    B.FRAME_HOOK = film
    result = B.run_one((dict(trial, cand=candidate), run))
    film.close()
    if result.get('outcome') == 'error':
        raise RuntimeError(f"{trial['tag']} {label}: {result.get('error')}")
    return {'tag': trial['tag'], 'candidate': candidate, 'label': label,
            'outcome': result.get('outcome'), 'success': bool(result.get('success'))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True)
    parser.add_argument('--adapted', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials = {x['tag']: x for x in B.trials('results/shape_diagnostic/shapes.csv', range(1))}
    baseline = {x['tag']: x for x in csv.DictReader(open(Path(args.original) / 'trials.csv'))}
    candidates = {(x['tag'], int(x['cand'])): x for x in csv.DictReader(open(Path(args.adapted) / 'candidates.csv'))}
    jobs = []
    for tag, candidate in EXAMPLES:
        jobs += [(trials[tag], args.original, 0, 'Original B0', out / f'{tag}__b0.mp4'),
                 (trials[tag], args.adapted, candidate, 'Width adapted + M2', out / f'{tag}__m2.mp4')]
    with Pool(4, maxtasksperchild=1) as pool:
        outcomes = pool.map(render_one, jobs)
    manifest = []
    for i, (tag, candidate) in enumerate(EXAMPLES):
        left, right = outcomes[2 * i:2 * i + 2]
        expected_left = baseline[tag]['success'] == 'True'
        expected_right = candidates[tag, candidate]['success'] == 'True'
        if left['success'] != expected_left or right['success'] != expected_right:
            raise RuntimeError(f'{tag}: rendered outcomes differ from logged trials: {left}, {right}')
        both = out / f'{tag}.mp4'
        subprocess.run([ffmpeg(), '-y', '-loglevel', 'error', '-i', str(out / f'{tag}__b0.mp4'),
                        '-i', str(out / f'{tag}__m2.mp4'), '-filter_complex',
                        '[0:v]pad=iw+8:ih:0:0:white[a];[a][1:v]hstack=inputs=2:shortest=0,scale=1440:-2[v]',
                        '-map', '[v]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24',
                        '-movflags', '+faststart', str(both)], check=True)
        manifest.append({'tag': tag, 'left': left, 'right': right, 'video': both.name,
                         'reproduced_logged_success': True})
        print(tag, left['outcome'], 'vs', right['outcome'], flush=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
