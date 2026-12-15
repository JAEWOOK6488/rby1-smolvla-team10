"""Run T1 with SmolVLA and optional forward reach correction."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
RELEASE_CODE = HERE.parent
sys.path.insert(0, str(RELEASE_CODE / "core"))
import project_paths as paths

from camera_xy import predict
from reach import FirstCloseReach


WRIST_HEIGHT_LIMITS = (.769, .813)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("T1",), default="T1")
    parser.add_argument("--policy-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds-dir", required=True, type=Path)
    parser.add_argument("--episodes", type=int, choices=range(1, 51), default=50, metavar="1–50")
    parser.add_argument("--n-action-steps", type=int, choices=(15,), default=15)
    parser.add_argument("--camera-profile", required=True, type=Path)
    parser.add_argument("--first-close-reach", action="store_true")
    args = parser.parse_args()

    seeds = json.loads((args.seeds_dir / f"{args.task}.json").read_text())["seeds"][:args.episodes]
    if (len(seeds) != args.episodes or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        parser.error(f"{args.task} evaluation requires {args.episodes} distinct seed integers")
    horizon = json.loads((paths.ROOT / "vla_lab/eval_horizons.json").read_text())[args.task]
    calibration = json.loads(args.camera_profile.read_text())
    fit_seeds = calibration["training_seeds"]
    if (calibration["task"] != args.task or not 45 <= len(fit_seeds) <= 50
            or len(set(fit_seeds)) != len(fit_seeds) or any(not 0 <= seed <= 9999 for seed in fit_seeds)):
        parser.error(f"{args.task} calibration requires 45 to 50 distinct training seeds in 0..9999")

    sources = [Path(__file__), HERE / "reach.py", HERE / "camera_xy.py",
               RELEASE_CODE / "core/sim_env.py", args.camera_profile]
    settings = {"task": args.task, "first_close_reach": args.first_close_reach,
                "n_action_steps": args.n_action_steps, "horizon": horizon,
                "checkpoint": str(args.policy_path.resolve()),
                "checkpoint_files": {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
                                     for p in sorted(args.policy_path.glob("*")) if p.is_file()},
                "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    paths.prepare_assets()
    import pinocchio  # noqa: F401
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    try:
        execute(app, args, seeds, horizon, calibration, signature)
    finally:
        app.close()


def execute(app, args, seeds, horizon, calibration, signature):
    import numpy as np
    import pinocchio
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import rby1_format as rb
    import sim_env

    env = sim_env.TaskEnv(app, args.task, front_video_size=None)
    instruction = env.meta["Language Instruction"]
    arms, fingers = rb._idx(env.names)
    left = env.arms["left"]
    left_indices = env.qidx[left]
    policy = SmolVLAPolicy.from_pretrained(str(args.policy_path)).to("cuda").eval()
    from noise_ensemble import enable_noise_ensemble
    enable_noise_ensemble(policy, 16)
    print("Noise samples per action chunk: 16", flush=True)
    policy.config.n_action_steps = args.n_action_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(args.policy_path),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})

    def edit_left(action, positions, offset):
        point, rotation = env.tcp("left")
        goal = point + [offset, 0., 0.]
        for _ in range(5):
            env.fk(positions)
            current, orientation = env.tcp("left")
            error = np.r_[goal - current, pinocchio.log3(rotation @ orientation.T)]
            if np.linalg.norm(error) < .0003:
                break
            jacobian = pinocchio.getFrameJacobian(env.model.model, env.model.data, env.model.frame["left"],
                                                   pinocchio.LOCAL_WORLD_ALIGNED)[:, left_indices]
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .015**2 * np.eye(6), error)
            positions[left] = np.clip(positions[left] + np.clip(delta, -.06, .06),
                                      env.limits[left, 0], env.limits[left, 1])
        env.fk(positions)
        movement = env.tcp("left")[0] - point
        if not 0.0005 < movement[0] <= offset * 1.08 or np.linalg.norm(movement[1:]) > .001:
            return 0.
        action[7:14] = positions[left]
        return float(movement[0])

    output = args.output / args.task
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        path = output / f"episode_seed{seed}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                record = json.loads(str(saved["episode_record"]))
                if str(saved["run_signature"]) != signature or record["seed"] != seed or record["success"] != bool(saved["success"]):
                    raise ValueError(f"Cannot resume with changed settings: {path}")
                records.append(record)
            continue
        env.reset(seed)
        policy.reset()
        torch.manual_seed(seed)
        trace, actions = [], []
        contacts = {}
        reach = None
        adjusted_frames = 0
        peak_x = 0.
        first_left_close = None
        success = False
        started = time.monotonic()
        for step in range(1, horizon + 1):
            env.success.update()
            if env.success.success_original:
                success = True
                break
            images, _ = env.capture()
            if step == 1:
                location = predict(images["first_person"], calibration)
                target_xy = None if location is None else location + calibration["grasp_offset_m"]
                reach = FirstCloseReach(target_xy, WRIST_HEIGHT_LIMITS)
            q = env.get_q()
            env.fk(q)
            row = {f"tcp_{side}": env.tcp(side)[0].tolist() for side in ("left", "right")}
            row.update({f"open_{side}": float(rb.opening(q, fingers, side)) for side in ("left", "right")})
            for name in ("bowl", "plate"):
                row[name] = env.object_center(name)[:3].round(4).tolist()
            trace.append(row)
            batch = {"observation.state": torch.from_numpy(rb.state16(q[None], env.names)).float(),
                     "task": [instruction]}
            for camera, key in rb.CAMERA_KEYS.items():
                rgb = torch.from_numpy(np.ascontiguousarray(images[camera])).permute(2, 0, 1).float() / 255.
                batch[f"observation.images.{key}"] = rgb[None]
            with torch.inference_mode():
                action = post(policy.select_action(pre(batch))).float().cpu().numpy().reshape(-1)
            jaw_closed = action[15] <= .5
            if jaw_closed and first_left_close is None:
                first_left_close = step
                reach.start(step, row["tcp_left"])
            if args.first_close_reach and reach.started is not None and not reach.finished:
                proposed = env.target.copy()
                proposed[arms] = action[:14]
                env.fk(proposed)
                offset = reach.update(step, env.tcp("left")[0][0], jaw_closed)
                if offset > .0005:
                    achieved = edit_left(action, proposed, offset)
                    adjusted_frames += int(achieved > .0005)
                    peak_x = max(peak_x, achieved)
            actions.append(action.tolist())
            env.target[arms] = action[:14]
            env.grip_open["right"], env.grip_open["left"] = bool(action[14] > .5), bool(action[15] > .5)
            env.finger_step()
            env.apply(env.target.copy())
            for pair in env.self_contact:
                if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                    key = "|".join(pair)
                    contacts[key] = contacts.get(key, 0) + 1
        record = {"task": args.task, "seed": seed, "success": success, "steps": step, "self_contact_frames": contacts,
                  "first_close_frame": first_left_close, "reach_eligible": reach.started is not None,
                  "forward_reach_frames": adjusted_frames, "forward_max_reach_m": peak_x,
                  "wall_seconds": round(time.monotonic() - started, 1)}
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, actions=np.asarray(actions, dtype=np.float32),
                                trace=np.asarray([json.dumps(row) for row in trace]), landmarks="{}",
                                success=success, episode_record=json.dumps(record), run_signature=signature)
        temporary.replace(path)
        records.append(record)
        print(f"{args.task} seed {seed}: {success}, {adjusted_frames} adjusted frames, {record['wall_seconds']}s", flush=True)
    (output / "episodes.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps({"task": args.task, "episodes": len(records),
                                                     "successes": sum(row["success"] for row in records)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
