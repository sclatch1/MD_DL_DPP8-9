#!/bin/bash
set -euo pipefail

source /project_antwerp/MD_DL_DPP8-9/setup_script.sh

models_dir="/project_antwerp/MD_DL_DPP8-9/output/models/DCNN"
# Run names use YYYYMMDD-HHMMSS, so sorting selects the newest run.
latest_run=$(find "$models_dir" -mindepth 1 -maxdepth 1 -type d -name '????????-??????' | sort | tail -n 1)
if [ -z "$latest_run" ]; then
  echo "No timestamped run directory found in $models_dir" >&2
  exit 1
fi

checkpoint_path=$(ls -t "$latest_run"/current_best_model* 2>/dev/null | sed -n '1p' || true)
if [ ! -f "$checkpoint_path" ]; then
  echo "No current_best_model checkpoint found in $latest_run" >&2
  exit 1
fi

echo "Using checkpoint: $checkpoint_path"
output_dir="${1:?Usage: bash run_saliency.sh /path/to/new_output_dir}"
image_dir="/project_antwerp/MD_DL_DPP8-9/dataset/images"
split="train"  # Process every image in every training shard/batch file.


python3 -m src.cli.generate_saliency_maps \
  --image-dir "$image_dir" \
  --checkpoint "$checkpoint_path" \
  --output-dir "$output_dir" \
  --split "$split" \
  2>&1
