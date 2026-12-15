#!/usr/bin/env bash
set -euo pipefail

submission="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${RBY1_REPO:?Set RBY1_REPO to the Week 12 lightwheel_rby1_transfer checkout}"
if [[ -n "${RBY1_ENV_FILE:-}" ]]; then
    source "$RBY1_ENV_FILE"
fi
repo="$(cd -- "$RBY1_REPO" && pwd)"
: "${RBY1_DATASETS_ROOT:?Set RBY1_DATASETS_ROOT to a new absolute directory for reproduced datasets}"
: "${RBY1_TRAIN_OUTPUT:?Set RBY1_TRAIN_OUTPUT to an absolute output directory}"
export RBY1_DATASETS_ROOT
mkdir -p "$RBY1_DATASETS_ROOT" "$RBY1_TRAIN_OUTPUT"
dataset="$RBY1_DATASETS_ROOT/vla_lab/merged/RBY1-T1-T10-Oracle"
baseline="$RBY1_TRAIN_OUTPUT/baseline"
final="$RBY1_TRAIN_OUTPUT/alpha12"
rename_map='{"observation.images.front":"observation.images.camera1","observation.images.left":"observation.images.camera2","observation.images.right":"observation.images.camera3"}'

cd "$repo"
export PYTHONPATH="$submission/code/training:$repo/vla_lab/scripts${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    data)
        for task in T{1..10}; do
            destination="$RBY1_DATASETS_ROOT/vla_lab/$task/oracle"
            ./run_python.sh "$submission/code/training/collect_oracle.py" \
                --task "$task" --num-demos 50 --seed-start 0 --max-attempts 150 --output "$destination"
            python - "$destination" <<'PY'
import json
from pathlib import Path
import sys
log = Path(sys.argv[1]).with_name("oracle_raw") / "oracle_attempts.jsonl"
attempts = [json.loads(line) for line in log.read_text().splitlines()]
if any(not 0 <= row["seed"] <= 9999 for row in attempts) or sum(bool(r["saved"]) for r in attempts) != 50:
    raise ValueError(f"{log}: expected 50 saved demonstrations from permitted training seeds")
PY
            ./export_dataset.sh --output "$destination" --format rby1 --validate
        done
        ./run_python.sh "$submission/code/training/merge_datasets.py" \
            --inputs "$RBY1_DATASETS_ROOT"/vla_lab/T{1..10}/oracle --output "$dataset"
        ;;
    baseline|alpha12)
        common=(--policy.device=cuda --policy.push_to_hub=false
            --dataset.repo_id=local/RBY1-T1-T10-Oracle "--dataset.root=$dataset"
            "--rename_map=$rename_map" --batch_size=16 --save_freq=5000 --log_freq=100
            --num_workers=4 --seed=1000 --wandb.enable=false)
        if [[ "$1" == baseline ]]; then
            command=(./run_python.sh "$submission/code/training/train_smolvla.py"
                --max-vram-gb 7.0 -- "${common[@]}"
                --policy.path=lerobot/smolvla_base --policy.scheduler_decay_steps=25000
                --steps=25000 "--output_dir=$baseline")
        else
            test -f "$baseline/checkpoints/025000/pretrained_model/model.safetensors"
            command=(./run_python.sh "$submission/code/training/train_grasp_weighted.py"
                --grasp-alpha 12 --grasp-window 10 --max-vram-gb 7.0 -- "${common[@]}"
                "--policy.path=$baseline/checkpoints/025000/pretrained_model"
                --policy.optimizer_lr=5e-5 --policy.scheduler_decay_lr=2.5e-6
                --policy.scheduler_warmup_steps=200 --policy.scheduler_decay_steps=20000
                --steps=20000 "--output_dir=$final")
        fi
        python "$repo/vla_lab/scripts/vram_monitor.py" --out "$RBY1_TRAIN_OUTPUT/$1-vram.csv" -- "${command[@]}"
        ;;
    *)
        printf 'Usage: %s {data|baseline|alpha12}\n' "$0" >&2
        exit 2
        ;;
esac
