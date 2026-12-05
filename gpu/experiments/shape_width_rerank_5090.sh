#!/bin/bash
# Explore frozen M2 on newly executed width-adapted candidates; never train on shape outcomes.
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/project/results/shape_diagnostic/models
export YCB_MODELS=/root/anygrasp-work/data/ycb MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/shape_diagnostic/shapes.csv")); print(",".join("{}__s0__k{}".format(r["name"],k) for r in rows for k in range(6)))')
/root/anygrasp-work/sim/bin/python scripts/run_b0.py candidates --final-set results/shape_diagnostic/shapes.csv --out results/shape_width_pilot --seeds 0:6 --only "$TAGS" --jobs 36 --k 10
/root/anygrasp-work/sim/bin/python scripts/eval_rerank.py --run results/shape_width_pilot --mass 0.45 --jobs 12 --output results/shape_width_pilot/contact_features.csv
/root/anygrasp-work/sim/bin/python scripts/eval_width_rerank.py --train results/b0_m045_v2/candidates_features.csv --features results/shape_width_pilot/contact_features.csv --scenes results/shape_width_pilot/candidates.csv
