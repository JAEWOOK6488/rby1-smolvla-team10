"""Run the ten validated inference profiles with one checkpoint."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


root = Path(__file__).resolve().parent
profile = json.loads((root / "evaluation_profiles.json").read_text())
repo = Path(os.environ.get("RBY1_REPO", root.parent / "lightwheel_rby1_transfer")).expanduser().resolve()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--policy-path", required=True, type=lambda v: Path(v).expanduser().resolve())
parser.add_argument("--output", required=True, type=lambda v: Path(v).expanduser().resolve())
parser.add_argument("--task", default="all", choices=("all", *profile["tasks"]))
parser.add_argument("--seeds-dir", type=lambda v: Path(v).expanduser().resolve())
parser.add_argument("--episodes", type=int, choices=range(1, 51), default=50, metavar="1–50")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
if not (repo / "run_python.sh").is_file():
    parser.error("Set RBY1_REPO to the Week 12 lightwheel_rby1_transfer checkout")
horizons_path = repo / "vla_lab/eval_horizons.json"
if not horizons_path.is_file() or json.loads(horizons_path.read_text()) != json.loads(
    (root / "configs/eval_horizons.json").read_text()
):
    parser.error("The checkout's eval_horizons.json differs from the recorded evaluation settings")
if not all((args.policy_path / item).is_file() for item in ("config.json", "model.safetensors")):
    parser.error(f"Pretrained model files are missing in {args.policy_path}")
tasks = list(profile["tasks"]) if args.task == "all" else [args.task]
for task in tasks:
    evaluator = Path(profile["tasks"][task]["evaluator"])
    if not evaluator.is_absolute():
        evaluator = root / evaluator
    if not evaluator.is_file():
        parser.error(f"Evaluator is missing: {evaluator}")
    seeds_dir = args.seeds_dir or repo / "vla_lab/eval_seeds"
    seeds = json.loads((seeds_dir / f"{task}.json").read_text())["seeds"]
    if len(seeds) < args.episodes or len(set(seeds[:args.episodes])) != args.episodes:
        parser.error(f"{task} requires {args.episodes} distinct seeds in {seeds_dir}")
    command = [str(repo / "run_python.sh"), str(evaluator), "--policy-path", str(args.policy_path),
               "--output", str(args.output), "--episodes", str(args.episodes), "--seeds-dir", str(seeds_dir)]
    if task != "T10":
        command.extend(("--task", task))
    command.extend(str(root / arg) if arg.startswith("code/") else arg for arg in profile["tasks"][task]["options"])
    print(shlex.join(command), flush=True)
    if args.dry_run:
        continue
    destination = args.output / task
    destination.mkdir(parents=True, exist_ok=True)
    task_lock = (destination / ".evaluation.lock").open("a")
    fcntl.flock(task_lock, fcntl.LOCK_EX)
    command_file = destination / "evaluation_command.txt"
    encoded = shlex.join(command) + "\n"
    if command_file.exists() and command_file.read_text() != encoded:
        parser.error(f"Output belongs to different settings: {destination}")
    command_file.write_text(encoded)
    if (destination / "summary.json").exists():
        continue
    search_path = (str(root / "code/core"), str(repo / "vla_lab/scripts"), os.environ.get("PYTHONPATH", ""))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(part for part in search_path if part)}
    monitored = [sys.executable, str(repo / "vla_lab/scripts/vram_monitor.py"), "--out",
                 str(destination / "vram.csv"), "--", *command]
    results = subprocess.run(monitored, cwd=repo, env=env)
    if results.returncode in {139, 245, 250}:
        print(f"{task}: simulator process terminated unexpectedly. Retrying once.", file=sys.stderr, flush=True)
        time.sleep(8)
        results = subprocess.run(monitored, cwd=repo, env=env)
    results.check_returncode()
