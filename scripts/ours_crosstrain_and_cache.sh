#!/bin/bash
# k=3 cross-training + caching for OUR dataset (monocular adaptation).
# Mirrors crosstrain.sh + crosscache.sh with k reduced 6 -> 3 (disclosed),
# experiment backbone_ours, sequential execution (no slurm).
#
# Usage: bash scripts/ours_crosstrain_and_cache.sh -d /mnt/dataset_vol/frame_export
set -e

DATA_DIR=""
while getopts "d:h" opt; do
  case "$opt" in
    d) DATA_DIR="$OPTARG" ;;
    h) echo "Usage: $0 -d <data_dir>"; exit 1 ;;
    *) exit 1 ;;
  esac
done
[ -z "$DATA_DIR" ] && { echo "Error: -d <data_dir> required"; exit 1; }

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
TRAIN="$ROOT_DIR/scripts/train.py"
CACHE="$ROOT_DIR/scripts/cache.py"

for i in 1 2 3; do
  python "$TRAIN" --data "$DATA_DIR" --experiment backbone_ours \
    --override dataset=cross_training/ours_part$i \
    --override experiment-name=crosstraining-backbone-ours-part$i \
    --override training.learning_rate=1e-5 --logger tensorboard
done

for i in 1 2 3; do
  python "$CACHE" --data "$DATA_DIR" --load crosstraining-backbone-ours-part$i \
    --cache-name motions --only-val --out-key joints_3D_cc
done

# Final full-Train backbone's predictions cached for the real Val sequences.
python "$CACHE" --data "$DATA_DIR" --load backbone_ours \
  --cache-name motions --only-val --out-key joints_3D_cc

echo "cross-train + cache done."
