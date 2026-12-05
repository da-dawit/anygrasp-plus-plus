#!/bin/bash
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/data/gso YCB_MODELS=/root/anygrasp-work/data/ycb
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/contact_pilot_5090
ln -sfn ../dev_5090/scenes results/contact_pilot_5090/scenes
ln -sfn ../dev_5090/cache results/contact_pilot_5090/cache
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/objects/final_set.csv")); print(",".join("{}__s{}__k{}".format(r["name"],s,k) for r in rows if r["name"]!="035_power_drill" for s in (0,4,8) for k in (0,1)))')
/root/anygrasp-work/sim/bin/python scripts/run_b0.py candidates --out results/contact_pilot_5090 --only "$TAGS" --seeds 0:6 --jobs 16 --k 10
/root/anygrasp-work/sim/bin/python scripts/eval_rerank.py --run results/contact_pilot_5090 --mass 0.45 --jobs 12 --output results/contact_pilot_5090/contact_features.csv
/root/anygrasp-work/sim/bin/python scripts/contact_feature_probe.py --features results/contact_pilot_5090/contact_features.csv --scenes results/contact_pilot_5090/candidates.csv --patch
