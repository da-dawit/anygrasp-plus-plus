"""Generate deterministic simple-shape assets for the separate no-shift B0 diagnostic.

These are intentionally separate from the original scanned-object benchmark. The long dimensions make
these shapes eligible for the existing hidden-core feasibility check even though this diagnostic uses shift 0.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', default='results/shape_diagnostic')
    args = ap.parse_args()
    out = Path(args.out)
    models = out / 'models'
    models.mkdir(parents=True, exist_ok=True)
    shapes = {
        'box_slim': trimesh.creation.box(extents=[.28, .045, .045]),
        'box_wide': trimesh.creation.box(extents=[.24, .060, .050]),
        'cylinder_slim': trimesh.creation.cylinder(radius=.0225, height=.28, sections=48),
        'cylinder_wide': trimesh.creation.cylinder(radius=.030, height=.24, sections=48),
    }
    rotation = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    for name, mesh in shapes.items():
        if name.startswith('cylinder'):
            mesh.apply_transform(rotation)
        folder = models / name
        (folder / 'coacd').mkdir(parents=True, exist_ok=True)
        mesh.export(folder / 'model.obj')
        mesh.export(folder / 'coacd' / 'model_collision_0.obj')
        Image.new('RGB', (8, 8), (128, 155, 190)).save(folder / 'texture.png')
    with open(out / 'shapes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['source', 'name'])
        w.writeheader()
        w.writerows({'source': 'gso', 'name': name} for name in shapes)
    print(f'Wrote {len(shapes)} shapes to {models}; run shift 0 only as a separate diagnostic.')


if __name__ == '__main__':
    main()
