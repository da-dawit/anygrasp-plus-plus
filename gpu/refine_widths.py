"""Experimental grasp-opening adaptation for a narrower gripper.

Cap detector-proposed widths, recompute the same model-free cloud collision check, and rerun NMS. This is
candidate generation, not evidence that the object fits or that the full arm path is collision free. It uses
only the existing depth cloud and detector proposals; all generated grasps still require physical evaluation.
"""
import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_grasps import nms_order  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--cache', required=True, help='directory containing original gsnet/*.npz')
    ap.add_argument('--out', required=True, help='output cache root; writes gsnet/*.npz')
    ap.add_argument('--max-width', type=float, default=0.08)
    ap.add_argument('--only', help='comma-separated scene tags; default uses all cached scenes')
    a = ap.parse_args()
    if not 0 < a.max_width <= 0.08:
        raise ValueError('max-width must be positive and within the Panda opening limit')
    if Path(a.cache).resolve() == Path(a.out).resolve():
        raise ValueError('use a separate output directory so the original detections remain intact')
    src = Path(os.environ.get('DETECTOR_SRC', '/root/src')) / 'graspness_unofficial' / 'utils'
    sys.path.insert(0, str(src))
    from collision_detector import ModelFreeCollisionDetector
    from graspnetAPI import GraspGroup

    out = Path(a.out) / 'gsnet'
    out.mkdir(parents=True, exist_ok=True)
    selected = set(a.only.split(',')) if a.only else None
    for path in sorted((Path(a.cache) / 'gsnet').glob('*.npz')):
        if selected is not None and path.stem not in selected:
            continue
        dest = out / path.name
        if dest.exists():
            continue
        with np.load(path) as old, np.load(Path(a.scenes) / path.name) as scene:
            data = {k: old[k] for k in old.files}
            g = old['grasps'].copy()
            changed = g[:, 1] > a.max_width
            g[changed, 1] = a.max_width
            cloud = scene['scene_points'] if 'scene_points' in scene else scene['points']
            checker = ModelFreeCollisionDetector(cloud, voxel_size=0.01)
            collision = np.asarray(checker.detect(GraspGroup(g), approach_dist=0.05,
                                                  collision_thresh=0.01), dtype=bool)
            order = nms_order(GraspGroup, g, ~collision)
            data.update(grasps=g, collision=collision, order=order,
                        width_capped=changed, width_cap_m=np.float32(a.max_width))
            np.savez_compressed(dest, **data)
        print(f'{path.stem}: {changed.sum()} capped, {len(order)} collision-free after NMS', flush=True)


if __name__ == '__main__':
    main()
