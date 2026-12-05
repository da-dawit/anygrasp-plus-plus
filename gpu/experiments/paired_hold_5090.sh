#!/bin/bash
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/data/gso YCB_MODELS=/root/anygrasp-work/data/ycb
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DETQ=/root/anygrasp-work/detq M3_NOISE_GROUP=holdpilot1
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/objects/final_set.csv")); print(",".join("{}__s{}__k0".format(r["name"],s) for r in rows if r["name"]!="035_power_drill" for s in (0,8)))')
for HOLD in 2.0 0.5; do
  M3_TEST_HOLD="$HOLD" /root/anygrasp-work/sim/bin/python scripts/run_m3.py --run results/dev_5090 --dev results/dev_5090 --policy agpp --out "results/m3_holdpilot_${HOLD}" --seeds 0:6 --only "$TAGS" --jobs 6
done
