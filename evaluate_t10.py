"""Use the verified T10 policy evaluator with the seed list supplied for this evaluation."""

import argparse
import json
from pathlib import Path
import sys

import project_paths


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--implementation-dir", type=Path, required=True)
parser.add_argument("--policy-path", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seeds-dir", type=Path, required=True)
parser.add_argument("--episodes", type=int, required=True)
parser.add_argument("--calibration", type=Path, required=True)
parser.add_argument("--limit-m", type=float, choices=(.03,), required=True)
parser.add_argument("--n-action-steps", type=int, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.implementation_dir))
sys.path.insert(0, str(Path(__file__).resolve().parent / "code/core"))
from continue_soup_xy import run_signature
from eval_can_xy import CHUNK, TASK, SOUP, evaluate

if args.n_action_steps != CHUNK:
    parser.error(f"T10 was validated with a fixed {CHUNK}-step interval")

seeds = json.loads((args.seeds_dir / f"{TASK}.json").read_text())["seeds"][:args.episodes]
if not 1 <= args.episodes <= 50 or len(seeds) != args.episodes or len(set(seeds)) != len(seeds):
    parser.error("The evaluation needs distinct seeds for all requested episodes")
horizon = json.loads((project_paths.ROOT / "vla_lab/eval_horizons.json").read_text())[TASK]
calibration = json.loads(args.calibration.read_text())
camera_profile = calibration["objects"][SOUP]
training_seeds = camera_profile["training_seeds"]
if (calibration["task"] != TASK or len(training_seeds) < 45 or len(set(training_seeds)) != len(training_seeds)
        or not all(0 <= s <= 9999 for s in training_seeds)):
    parser.error("The camera profile must come from distinct permitted training seeds")
destination = args.output / TASK
destination.mkdir(parents=True, exist_ok=True)
signature = run_signature(args, project_paths.ROOT, horizon)
project_paths.prepare_assets()
import pinocchio  # noqa: F401
from isaacsim import SimulationApp

print(f"T10 fixed replan interval {CHUNK}, horizon {horizon}", flush=True)
app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
try:
    evaluate(app, args, seeds, horizon, destination, camera_profile, signature)
finally:
    app.close()
