#!/usr/bin/env bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${WORKDIR}"

GPU="${GPU:-0}"

if [[ "$#" -eq 0 ]]; then
  datasets=("C" "D")
else
  datasets=("$@")
fi

for dataset in "${datasets[@]}"; do
  data_dir="${WORKDIR}/data/${dataset}"
  if [[ ! -d "${data_dir}" ]]; then
    echo "Missing dataset directory: ${data_dir}" >&2
    exit 1
  fi

  echo "Processing dataset: ${dataset}"
  python exp/run_GAT_failure_diagnosis.py \
    -H=4 \
    -L=8 \
    -fe=TCN \
    -bal=True \
    --data_dir "${data_dir}/" \
    --output_base_path "${WORKDIR}/output/failure_diagnosis/${dataset}/ours/" \
    --dataset_split_ratio 0.4 0.2 0.4 \
    --FI_feature_dim 3 \
    --input_clip_val 10.0 \
    --cfc_loss contrastive \
    --cfc_loss_weight 0.05 0 \
    --gpu "${GPU}"
done
