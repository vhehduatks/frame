#!/bin/bash
# Arm A1-full (IEEE VR 2027): k=3 cross-training + caching for the INJECTED
# backbone (backbone_ours_inj). Mirrors ours_crosstrain_and_cache.sh exactly
# (same folds ours_part{1,2,3}, same fold lr 1e-5) so the STF pair is matched.
# Caches land under cache/motions_inj. Requires PYTHONPATH to include
# <egoallo>/ours/frame_adapt (inject_adapter) and hmd12.npz in every action dir.
#
# Usage: bash scripts/ours_inj_crosstrain_and_cache.sh -d /mnt/dataset_vol/frame_export [-l <logs-path>]
set -e
DATA_DIR=""; LOGS=""
while getopts "d:l:h" opt; do
  case "$opt" in
    d) DATA_DIR="$OPTARG" ;;
    l) LOGS="$OPTARG" ;;
    h) echo "Usage: $0 -d <data_dir> [-l <logs-path>]"; exit 1 ;;
    *) exit 1 ;;
  esac
done
[ -z "$DATA_DIR" ] && { echo "Error: -d <data_dir> required"; exit 1; }
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
TRAIN="$ROOT_DIR/scripts/train.py"; CACHE="$ROOT_DIR/scripts/cache.py"
LOGOVR=(); [ -n "$LOGS" ] && LOGOVR=(--override "logs-path=$LOGS")

for i in 1 2 3; do
  python "$TRAIN" --data "$DATA_DIR" --experiment backbone_ours_inj \
    --override dataset=cross_training/ours_part$i \
    --override experiment-name=crosstraining-backbone-ours-inj-part$i \
    --override training.learning_rate=1e-5 "${LOGOVR[@]}" --logger tensorboard
done
for i in 1 2 3; do
  python "$CACHE" --data "$DATA_DIR" --load crosstraining-backbone-ours-inj-part$i \
    --cache-name motions_inj --only-val --out-key joints_3D_cc
done
# Final full-Train injected backbone -> real Val sequences.
python "$CACHE" --data "$DATA_DIR" --load backbone_ours_inj \
  --cache-name motions_inj --only-val --out-key joints_3D_cc
echo "inj cross-train + cache done."
