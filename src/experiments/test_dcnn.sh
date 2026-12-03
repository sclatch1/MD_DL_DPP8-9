#!/bin/bash

models_dir="/project_antwerp/MD_DL_DPP8-9/output/models/DCNN"
# Run names use YYYYMMDD-HHMMSS, so sorting selects the newest run.
latest_run=$(find "$models_dir" -mindepth 1 -maxdepth 1 -type d -name '????????-??????' | sort | tail -n 1)
if [ -z "$latest_run" ]; then
    echo "No timestamped run directory found in $models_dir" >&2
    exit 1
fi

checkpoint_path=$(ls -t "$latest_run"/current_best_model* 2>/dev/null | head -n 1)
if [ ! -f "$checkpoint_path" ]; then
    echo "No current_best_model checkpoint found in $latest_run" >&2
    exit 1
fi

echo "Testing checkpoint: $checkpoint_path"
python3 -m src.cli.test_model --checkpoint "$checkpoint_path" --splits external test
