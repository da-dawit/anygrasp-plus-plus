#!/bin/bash
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/data/gso YCB_MODELS=/root/anygrasp-work/data/ycb
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/b0_holdpilot
ln -sfn ../dev_5090/scenes results/b0_holdpilot/scenes
ln -sfn ../dev_5090/cache results/b0_holdpilot/cache
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/objects/final_set.csv")); print(",".join("{}__s{}__k0".format(r["name"],s) for r in rows if r["name"]!="035_power_drill" for s in (0,8)))')
/root/anygrasp-work/sim/bin/python scripts/run_b0_timed.py run --out results/b0_holdpilot --seeds 0:6 --only "$TAGS" --jobs 6
