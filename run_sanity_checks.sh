#!/usr/bin/env bash
set -euo pipefail


project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
models_dir="$project_dir/output/models/SCNN"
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
image_dir="$project_dir/dataset/images"
split="train val test"
device="cuda"
output_dir="${1:?Usage: bash run_sanity_checks.sh output/new_sanity_run}"


source "$project_dir/setup_script.sh"



# All five layers, all three methods, and seeds 42/43/44 are the Python defaults.
exec python3 -u -m src.cli.sanity_check_layers \
  --image-dir "$image_dir" \
  --checkpoint "$checkpoint_path" \
  --output-dir "$output_dir" \
  --split "$split" \
  --device "$device" \
  2>&1
