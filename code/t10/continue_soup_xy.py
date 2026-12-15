"""Resume one fixed-15 soup-can condition over a range of public seeds."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from . import eval_can_xy as reference
else:
    import eval_can_xy as reference


def run_signature(args, root, horizon):
    """Match the signature of the original evaluator so completed trials can be reused."""
    original = Path(reference.__file__)
    sources = [original, original.with_name("can_grasp_correction.py"), original.with_name("can_position.py"),
               args.calibration, original.parents[1] / "core/sim_env.py"]
    inputs = {"limit_m": args.limit_m, "horizon": horizon, "n_action_steps": reference.CHUNK,
              "sources": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
              "checkpoint": str(args.policy_path.resolve()),
              "checkpoint_files": {path.name: [path.stat().st_size, path.stat().st_mtime_ns]
                                   for path in sorted(args.policy_path.iterdir()) if path.is_file()}}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--limit-m", type=float, choices=(0., .03), required=True)
    parser.add_argument("--episode-prefix", type=int, choices=range(10, 51, 5), required=True)
    parser.add_argument("--episode-start", type=int, default=0, help="zero-based index of the first seed")
    parser.add_argument("--print-signature", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.episode_start < args.episode_prefix:
        parser.error("episode-start must be smaller than episode-prefix and at least zero")
    import project_paths as paths

    task = reference.TASK
    vla = paths.ROOT / "vla_lab"
    sys.path.insert(0, str(vla / "scripts"))
    horizon = json.loads((vla/"eval_horizons.json").read_text())[task]
    seeds = json.loads((vla/f"eval_seeds/{task}.json").read_text())["seeds"]
    if seeds != list(range(100000, 100050)):
        parser.error("The T10 public seed list differs from the recorded experiment")
    calibration = json.loads(args.calibration.read_text())
    profile = calibration["objects"][reference.SOUP]
    fitted = profile["training_seeds"]
    if (calibration["task"] != task or len(fitted) < 45
            or len(set(fitted)) != len(fitted) or not all(0 <= seed <= 9999 for seed in fitted)):
        parser.error("T10 requires a camera profile fitted on distinct training seeds in 0..9999")
    signature = run_signature(args, paths.ROOT, horizon)
    if args.print_signature:
        print(signature)
        return
    output = args.output/task
    output.mkdir(parents=True, exist_ok=True)
    paths.prepare_assets()
    import pinocchio  # noqa: F401
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    try:
        reference.evaluate(app, args, seeds[args.episode_start:args.episode_prefix], horizon, output, profile, signature)
    finally:
        app.close()


if __name__ == "__main__":
    main()
