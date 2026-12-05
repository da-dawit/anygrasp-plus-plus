#!/bin/bash
# Separate professor-requested diagnostic: four simple shapes, six seeds, no CoM shift.
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/project/results/shape_diagnostic/models
export YCB_MODELS=/root/anygrasp-work/data/ycb MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/shape_diagnostic/shapes.csv")); print(",".join("{}__s0__k{}".format(r["name"],k) for r in rows for k in range(6)))')
/root/anygrasp-work/sim/bin/python scripts/run_b0.py scenes --final-set results/shape_diagnostic/shapes.csv --out results/shape_diagnostic --seeds 0:6 --only "$TAGS" --jobs 6
DETECTOR_SRC=/root/anygrasp-work/src /root/anygrasp-work/gn/bin/python gpu/detect_grasps.py --detector gsnet --weights /root/anygrasp-work/weights --scenes results/shape_diagnostic/scenes --out results/shape_diagnostic/cache
/root/anygrasp-work/sim/bin/python scripts/run_b0.py run --final-set results/shape_diagnostic/shapes.csv --out results/shape_diagnostic --seeds 0:6 --only "$TAGS" --jobs 6
