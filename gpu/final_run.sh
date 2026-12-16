#!/usr/bin/env bash
# The final test: the nine objects on seeds 12-17 and the 21 kept-aside objects, half of the 42 other objects
# (results/train/new_test.csv, ten scenes each, listed in TAGS), every method on the same scenes.
#
#   OUT=results/final TAGS=$(cat results/train/new_test_tags.txt) bash gpu/final_run.sh
#
# Needs env.sh of the simulation setup (object folders including the kept-aside objects, mass), both Python
# environments, and gpu/detect_service.py running on $DETQ for the midpoint version's regrasps. JOBS is the number of
# simulations at once. AnyGrasp++ ranks with the saved tables of its development tries (results/rank_tables).
set -euo pipefail
cd "$(dirname "$0")/.."
SIM=${SIM:-/root/envs/sim/bin/python}; GN=${GN:-/root/envs/gn/bin/python}; JOBS=${JOBS:-16}
RANK=(--tables results/rank_tables --dev results/pool_ref,results/pool_det,results/pool_ref_new)
MAIN=(--seeds 12:18)
NEW=(--final-set results/train/new_test.csv --seeds 0:10 --only "$TAGS")
say() { echo "$(date +%T) $*"; }

for S in main new; do
  D=$OUT/$S; A=("${MAIN[@]}"); [ $S = new ] && A=("${NEW[@]}")
  mkdir -p $D/logs
  say "$S: images and detections"
  $SIM scripts/run_b0.py scenes "${A[@]}" --out $D --jobs $JOBS > $D/logs/scenes.log 2>&1
  for i in 0 1 2; do
    $GN gpu/detect_grasps.py --detector gsnet --scenes $D/scenes --out $D/cache --shard $i/3 > $D/logs/detect$i.log 2>&1 &
  done
  wait
  say "$S: detector alone"
  $SIM scripts/run_b0.py run "${A[@]}" --out $D --jobs $JOBS > $D/logs/b0.log 2>&1
  say "$S: detector, next grasp at once"
  $SIM scripts/run_lift.py --data $D --first b0 "${A[@]}" --out $D/b0_next --jobs $JOBS > $D/logs/b0_next.log 2>&1
  say "$S: AnyGrasp++ at the midpoint"
  hold=(); [ $S = main ] && hold=(--hold-out)
  $SIM scripts/run_m3.py --run $D --policy agpp --out $D/m3 "${A[@]}" ${hold[@]+"${hold[@]}"} --jobs $JOBS \
    > $D/logs/m3.log 2>&1
  say "$S: AnyGrasp++ now"
  P_LOW=0 $SIM scripts/run_lift.py --data $D --first agpp "${RANK[@]}" "${A[@]}" --out $D/agpp --jobs $JOBS \
    > $D/logs/agpp.log 2>&1
done
say "done"
