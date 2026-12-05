#!/bin/bash
# Exploratory width-adaptation ablation, paired against the original 24 shape scenes.
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/project/results/shape_diagnostic/models
export YCB_MODELS=/root/anygrasp-work/data/ycb MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/shape_width_pilot
ln -sfn ../shape_diagnostic/scenes results/shape_width_pilot/scenes
DETECTOR_SRC=/root/anygrasp-work/src /root/anygrasp-work/gn/bin/python gpu/refine_widths.py --scenes results/shape_diagnostic/scenes --cache results/shape_diagnostic/cache --out results/shape_width_pilot/cache
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/shape_diagnostic/shapes.csv")); print(",".join("{}__s0__k{}".format(r["name"],k) for r in rows for k in range(6)))')
/root/anygrasp-work/sim/bin/python scripts/run_b0.py run --final-set results/shape_diagnostic/shapes.csv --out results/shape_width_pilot --seeds 0:6 --only "$TAGS" --jobs 6
