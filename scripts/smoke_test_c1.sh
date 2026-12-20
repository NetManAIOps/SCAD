#!/usr/bin/env bash
# Train and test on the public C1 text files without reading archived pickles.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
archive="${1:?Usage: bash scripts/smoke_test_c1.sh path/to/C1.zip}"
work="$(mktemp -d /tmp/scad-c1.XXXXXXXX)"
trap 'rm -rf -- "$work"' EXIT
unzip -q "$archive" C1/faults.csv C1/graph.yml C1/metrics.norm.csv \
    C1/anomaly_direction_constraint.json -d "$work"
cd "$root"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export DGLBACKEND=pytorch SCAD_CACHE_DIR="$work/cache"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python exp/run_GAT_failure_diagnosis.py \
    -H=4 -L=8 -fe=TCN -bal=True \
    --data_dir "$work/C1/" --metrics_path "$work/C1/metrics.norm.csv" \
    --output_base_path "$root/output/smoke/" --dataset_split_ratio 0.4 0.2 0.4 \
    --FI_feature_dim 3 --input_clip_val 10.0 \
    --cfc_loss contrastive --cfc_loss_weight 0.05 0 --gpu 0
