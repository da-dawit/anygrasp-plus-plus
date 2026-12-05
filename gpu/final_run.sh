#!/usr/bin/env bash
# All methods on one set of scenes: new images, detections, then every method on the same scenes. Rerunning resumes.
#
#   SEEDS=12:18 OUT=results/final bash gpu/final_run.sh
#
# ONLY=tag,tag runs a few scenes, JOBS is the number of simulations at once. Needs env.sh of the simulation setup
# (object folders, mass) and both Python environments. Every learned ranking is fit without the scene's object.
set -euo pipefail
cd "$(dirname "$0")/.."
SIM=${SIM:-/root/envs/sim/bin/python}; GN=${GN:-/root/envs/gn/bin/python}; JOBS=${JOBS:-120}
DEV=${DEV:-results/pool_ref,results/pool_det}; DEV_DATA=${DEV_DATA:-../data/server/results/b0_m045_v2}
only=(); [ -n "${ONLY:-}" ] && only=(--only "$ONLY")
mkdir -p "$OUT/logs"
say() { echo "$(date +%T) $*"; }

say "images"
$SIM scripts/run_b0.py scenes --seeds "$SEEDS" --out "$OUT" --jobs "$JOBS" "${only[@]}" > "$OUT/logs/scenes.log" 2>&1
say "detections"
pids=()
for i in 0 1 2; do
  $GN gpu/detect_grasps.py --detector gsnet --scenes "$OUT/scenes" --out "$OUT/cache" --shard $i/3 \
    > "$OUT/logs/detect$i.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

say "detector alone"
$SIM scripts/run_b0.py run --seeds "$SEEDS" --out "$OUT" --jobs "$JOBS" "${only[@]}" > "$OUT/logs/b0.log" 2>&1

say "midpoint methods (new detections for the regrasps)"
export DETQ=$PWD/$OUT/detq
services=()
for i in 1 2 3 4; do $GN gpu/detect_service.py --queue "$DETQ" > "$OUT/logs/service$i.log" 2>&1 & services+=($!); done
trap 'kill "${services[@]}" 2>/dev/null || true' EXIT
m3=()
for p in retry agpp; do
  $SIM scripts/run_m3.py --run "$OUT" --policy $p --out "$OUT/m3" --seeds "$SEEDS" --hold-out --jobs $((JOBS / 2)) \
    "${only[@]}" > "$OUT/logs/m3_$p.log" 2>&1 &
  m3+=($!)
done
for p in "${m3[@]}"; do wait "$p"; done
kill "${services[@]}" 2>/dev/null || true

loop() {  # name, options
  n=$1; shift; say "loop: $n"
  $SIM scripts/run_loop.py --data "$OUT" --dev "$DEV" --dev-data "$DEV_DATA" --out "$OUT/loop/$n" --seeds "$SEEDS" \
    --jobs "$JOBS" "${only[@]}" "$@" > "$OUT/logs/loop_$n.log" 2>&1
}
loop agpp --first agpp --pool refined
loop agpp_unrefined --first agpp --pool as_detected --rules blind,noisy
loop center --first center --pool refined
loop detector_widths --first b0 --pool as_detected
say "done"
grep -h "success\|with regrasp\|one grasp" "$OUT"/logs/{b0,m3_*,loop_*}.log || true
