# AnyGrasp++

Grasp detectors like AnyGrasp pick a grasp from the object's shape alone, so they fail when the weight is somewhere the shape doesn't show (like the head of a hammer). AnyGrasp++ keeps the detector, picks better grasps from its list, and feels the weight at the wrist while it lifts. If the object starts to tip, the arm sets it back down and tips it up about the heavy end. If the grasp barely holds, it lets go and takes the next grasp right away, without going back to the start or taking a new image.

![Hammer with its CoM shifted 8 cm. Left: GSNet alone. Right: AnyGrasp++](results/videos/048_hammer__s8__k0.gif)

Final project for DA434 (Embodied Intelligence), Dawit Chun. Simulated in MuJoCo with a Franka Panda and GSNet as the detector.

**Project page with videos and results: https://da-dawit.github.io/anygrasp-plus-plus/**

Final report: [docs/Final_DawitChun_Report.pdf](docs/Final_DawitChun_Report.pdf)

## Results

Development scenes, at most 3 grasps. Time is robot time per scene in the simulation.

| | 9 objects (270 scenes) | 21 other objects (210 scenes) |
|---|---|---|
| B0 (GSNet's best reachable grasp) | 36%, 12.8 s | 25%, 9.5 s |
| B0, next grasp right away when the lift fails | 46%, 20.4 s | 31%, 15.8 s |
| AnyGrasp++ at the midpoint | 52% | 30% |
| AnyGrasp++ now | 71%, 17.9 s | 54%, 18.7 s |

I tuned it on these scenes. The final test, run once after the method was frozen, uses seeds 12-17 for the nine objects and the other 21 of the 42 other objects, kept aside until then:

| | 9 objects, new seeds (270 scenes) | 21 kept-aside objects (210 scenes) |
|---|---|---|
| B0 (GSNet's best reachable grasp) | 33%, 16.8 s | 20%, 14.2 s |
| B0, next grasp right away when the lift fails | 39%, 20.7 s | 33%, 16.9 s |
| AnyGrasp++ at the midpoint | 50% | 30% |
| AnyGrasp++ now | 67%, 18.6 s | 50%, 20.1 s |

AnyGrasp++ came out 4 points lower than on the development scenes on both sets. B0 holds every object for 2 s and carries it more slowly, so its time isn't comparable with the others. Its development row comes from a faster rerun inside the lift code; the final row is `run_b0.py` itself, the same run as in the report.

Clearing a pile of six objects into a bin (25 new piles, every object at least 10 cm from the bin, at most 2 grasps per object): B0 put 58% in the bin at 22.1 s per object, AnyGrasp++ 50% at 30.7 s. In a pile my ranking, learned on single objects, picks worse grasps than GSNet's own score. My first run of this test (67% vs 51%) let objects start against the bin wall, so I fixed the layout and ran it again on new piles; the old piles run again on Dec 14 give 62% vs 52%.

Sorting a pile of twelve smaller objects into three boxes by type (90 new piles at three levels, at most 2 grasps per object): B0 sorted 70% at 23.5 s per object, AnyGrasp++ 82% at 22.8 s (arm and computing). This version ranks GSNet's grasps with trees learned from tries in other piles, skips grasps that run into the cloud or can't reach the object's box, adds its own grasps where GSNet has none, and lifts without the weight check.

## Running it

You need conda and ffmpeg. GSNet needs a Linux machine with an NVIDIA GPU.

```bash
conda create -n da434 python=3.12 && conda activate da434
pip install -r requirements.txt
bash scripts/setup_assets.sh    # Franka model
```

Quick run (a few seconds, no GPU, no assets): the final test's main table, the thresholds from the proposal, the failure modes and the main figure, from the saved results in `results/final`, `results/sort/final` and `results/pile/gap`. Running it again changes no file.

```bash
python scripts/final_results.py    # prints the tables, writes results/final/fig_final.png
python scripts/report_figures.py   # the report's other figures (needs ffmpeg for the video frames)
```

Seeds: each scene comes from its seed (`--seeds`), the ranking's trees use `random_state=0`, and the intervals resample objects with seed 0.

The GSNet weights can't be redistributed. Get `minkuresunet_realsense.tar` from github.com/graspnet/graspness_unofficial and put it in `/root/weights` on the GPU machine (or pass `--weights` to the detector scripts). Then run `bash gpu/setup_gpu.sh` there (about 15 min the first time).

The simulations read the object models from `$GSO_MODELS` and `$YCB_MODELS`:

```bash
git clone https://github.com/kevinzakka/mujoco_scanned_objects
python scripts/convert_ycb.py --raw <YCB scans, <name>/google_16k/> --out ycb/models
python scripts/make_collision.py --models mujoco_scanned_objects/models --names <object names, one per line>   # CoACD pieces, same for ycb/models
export GSO_MODELS=$PWD/mujoco_scanned_objects/models YCB_MODELS=$PWD/ycb/models
```

Main runs (I ran these on a rented 64-core GPU box):

```bash
export B0_MASS=0.45
MUJOCO_GL=egl python scripts/run_b0.py scenes --out results/b0_m045_v2
python gpu/detect_grasps.py --detector gsnet --scenes results/b0_m045_v2/scenes --out results/b0_m045_v2/cache
python scripts/run_b0.py run --out results/b0_m045_v2          # B0
while true; do python gpu/detect_service.py --queue /root/detq; sleep 1; done &   # GSNet for the regrasps (restarts after a CUDA error)
python scripts/run_m3.py --policy agpp --out results/m3_dev     # AnyGrasp++ at the midpoint
python scripts/run_pool.py --pool refined --data results/b0_m045_v2 --out results/pool_ref   # grasps the ranking learns from
python scripts/run_lift.py --data results/b0_m045_v2 --dev-data results/b0_m045_v2 --out results/lift_dev   # AnyGrasp++ now
MUJOCO_GL=egl python scripts/render_lift.py --picks results/videos/picks.json --out results/videos   # development clips: point --main-data, --new-data, --dev-data and --logged-b0 at the development runs
MUJOCO_GL=egl python scripts/render_lift.py --picks results/final_videos/picks.json --out results/final_videos --tables results/rank_tables --logged results/final/main/agpp,results/final/new/agpp --logged-b0 results/final/main/b0/trials.csv,results/final/new/b0/trials.csv   # final-test clips (needs scenes/ and cache/ of the final test)
python scripts/build_page.py
```

Piles:

```bash
O="--objects results/objects/final_set.csv,results/train/new_dev.csv"
MUJOCO_GL=egl python scripts/run_pile.py piles --seeds 200:460 --out results/pile_gap $O
python gpu/detect_grasps.py --detector gsnet --scenes results/pile_gap/scenes --out results/pile_gap/cache
P="--seeds 200:429 --out results/pile_gap"    # the first 25 piles that settle with the 10 cm gap
python scripts/run_pile.py run $P --method b0 --queue /root/detq
python scripts/run_pile.py run $P --method agpp_pile --queue /root/detq --dev results/pool_ref,results/pool_det,results/pool_ref_new --tables results/rank_tables
```

`piles --bin-gap 0 --seeds 100:140` makes the first piles (Dec 5), whose results are in `results/pile/final` (that run) and `results/pile/dec5_again` (the same piles run again on Dec 14 with the current code).

Sorting (test piles: seeds 500-524 and 600-624, the first 15 piles of each level):

```bash
L="--level easy,medium,hard"; O="--objects results/objects/final_set.csv,results/train/new_dev.csv"
MUJOCO_GL=egl python scripts/run_pile.py piles $L $O --seeds 100:130 --out results/sort_train
MUJOCO_GL=egl python scripts/run_pile.py piles $L $O --seeds 500:525 --out results/sort_test
python gpu/detect_grasps.py --detector gsnet --scenes results/sort_train/scenes --out results/sort_train/cache   # same for sort_test
python scripts/run_pile_pool.py $L --seeds 100:130 --out results/sort_train            # tries in the training piles
python scripts/run_pile_pool.py $L --seeds 100:130 --out results/sort_train --go-on    # the stopped ones again, lifting on
python scripts/rank_pile.py --pools results/sort_train/pool.jsonl --go results/sort_train/pool_go.jsonl --straight --save results/sort_train/rank_pile.pkl
python scripts/run_pile.py run $L --seeds 500:525 --out results/sort_test --method b0 --queue /root/detq
python scripts/run_pile.py run $L --seeds 500:525 --out results/sort_test --method agpp_sort --pile-model results/sort_train/rank_pile.pkl --queue /root/detq
# the second test set: the piles, detect and run lines again with --seeds 600:625 --out results/sort_test2
MUJOCO_GL=egl python scripts/render_pile.py --runs results/sort_test --tags easy500,medium506,hard500 --out results/sort_videos --queue /root/detq --methods b0,agpp_sort --pile-model results/sort_train/rank_pile.pkl
# medium506 was run again on Dec 16 on another machine (medium501's clip ended with a simulator glitch at release)
```

Final test (the scenes, then every method): `OUT=results/final TAGS=$(cat results/train/new_test_tags.txt) bash gpu/final_run.sh`.

For the fresh scenes, make them with `run_b0.py scenes --seeds 6:12 --out results/m045_fresh` and run the same steps on that folder (`--run results/m045_fresh` for `run_m3.py`).

## What's where

- `anygrasp_pp/` friction physics, objects, scene and camera, robot
- `scripts/` everything that makes a result
- `gpu/` detector setup
- `results/` the saved runs, figures and videos:
  - `final/` the final test (Table II, Figs. 5 and 7): `main` the nine objects, `new` the kept-aside objects, each with `b0`, `b0_next`, `m3` (midpoint version) and `agpp`; the report's figures are saved here too
  - `sort/final/` the sorting piles, both test sets (Fig. 5c); `pile/gap/` the piles of six; `pile/final/` and `pile/dec5_again/` the first piles
  - `pool_ref/`, `pool_det/` the development tries the ranking learns from (Fig. 8), saved as tables in `rank_tables/`; `final/lift_share.csv` is Fig. 4
  - `final_videos/` final-test clips, `pile_videos/` and `sort_videos/` the piles, `videos/` development clips
  - folders ending in `_5090` or `pilot`, and `tip/`, `m3_dev/` and the like, are development runs
- `docs/` the final report and the midpoint memo

## Credits

Franka model from MuJoCo Menagerie (Apache-2.0). Google Scanned Objects (CC BY 4.0) through K. Zakka's MuJoCo conversions (MIT). YCB objects (CC BY 4.0). CoACD (MIT). GSNet and graspnet-baseline are for noncommercial research only, so their weights and builds aren't in this repo. MinkowskiEngine and graspnetAPI (MIT).
