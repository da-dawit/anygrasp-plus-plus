#!/bin/bash
# Exploratory paired scanned-object test: two seeds and three CoM shifts per object.
set -euo pipefail
cd /root/anygrasp-work/project
export B0_MASS=0.45 GSO_MODELS=/root/anygrasp-work/data/gso YCB_MODELS=/root/anygrasp-work/data/ycb
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/width_scanned_pilot
ln -sfn ../dev_5090/scenes results/width_scanned_pilot/scenes
TAGS=$(/root/anygrasp-work/sim/bin/python -c 'import csv; rows=csv.DictReader(open("results/objects/final_set.csv")); print(",".join("{}__s{}__k{}".format(r["name"],s,k) for r in rows if r["name"]!="035_power_drill" for s in (0,4,8) for k in (0,1)))')
DETECTOR_SRC=/root/anygrasp-work/src /root/anygrasp-work/gn/bin/python gpu/refine_widths.py --scenes results/dev_5090/scenes --cache results/dev_5090/cache --out results/width_scanned_pilot/cache --only "$TAGS"
/root/anygrasp-work/sim/bin/python scripts/run_b0.py candidates --out results/width_scanned_pilot --only "$TAGS" --seeds 0:6 --jobs 36 --k 10
/root/anygrasp-work/sim/bin/python scripts/eval_rerank.py --run results/width_scanned_pilot --mass 0.45 --jobs 12 --output results/width_scanned_pilot/contact_features.csv
/root/anygrasp-work/sim/bin/python scripts/eval_width_rerank.py --train results/b0_m045_v2/candidates_features.csv --features results/width_scanned_pilot/contact_features.csv --scenes results/width_scanned_pilot/candidates.csv --baseline results/dev_5090/trials.csv --holdout-object --compare-features results/contact_pilot_5090/contact_features.csv
