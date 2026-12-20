#!/usr/bin/env bash
set -euo pipefail

WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${WORKDIR}"

GPU="${GPU:-0}"
dataset="${1:-B}"
data_dir="${WORKDIR}/data/${dataset}"
metrics_path="${2:-${data_dir}/metrics.norm.detect.drift.mean.pkl}"

if [[ ! -d "${data_dir}" ]]; then
  echo "Missing dataset directory: ${data_dir}" >&2
  exit 1
fi

if [[ ! -f "${data_dir}/drift.txt" ]]; then
  echo "Missing drift timestamp file: ${data_dir}/drift.txt" >&2
  exit 1
fi

if [[ ! -f "${metrics_path}" ]]; then
  echo "Missing adapted metrics file: ${metrics_path}" >&2
  exit 1
fi

python exp/run_sca.py \
  -H=4 \
  -L=8 \
  -fe=TCN \
  -bal=True \
  --data_dir "${data_dir}/" \
  --output_base_path "${WORKDIR}/output/sca/${dataset}/ours/" \
  --metrics_path "${metrics_path}" \
  --input_clip_val 10.0 \
  --max_epoch 500 \
  --early_stopping_epoch_patience 100 \
  --gpu "${GPU}"
