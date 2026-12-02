#!/usr/bin/env bash
set -euo pipefail


project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint_path="$project_dir/output/models/SCNN/sam_thesis_model/current_best_model_epoch_35.pth"
image_dir="$project_dir/dataset/images"
split="train"
device="cuda"
output_dir="${1:?Usage: bash run_sanity_checks.sh output/new_sanity_run}"


source "$project_dir/setup_script.sh"

if [[ ! -f "$checkpoint_path" ]]; then
  echo "SCNN checkpoint not found: $checkpoint_path" >&2
  echo "Set checkpoint_path at the top of run_sanity_checks.sh." >&2
  exit 1
fi

# Install missing attribution/metric dependencies in the job's Python environment.
python3 -m pip install -r "$project_dir/requirements-interpretability.txt"

# All five layers, all three methods, and seeds 42/43/44 are the Python defaults.
exec python3 -u -m src.cli.sanity_check_layers \
  --image-dir "$image_dir" \
  --checkpoint "$checkpoint_path" \
  --output-dir "$output_dir" \
  --split "$split" \
  --device "$device" \
  2>&1
