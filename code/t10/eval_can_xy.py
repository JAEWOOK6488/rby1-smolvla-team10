"""Matched fixed-15 SmolVLA evaluation of soup-can position correction on T10."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


TASK = "T10"
CHUNK = 15
SOUP = "alphabet_soup"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--limit-m", type=float, choices=(0., .03), required=True)
    parser.add_argument("--episodes", type=int, choices=(10, 50), default=10)
    a = parser.parse_args()

    import project_paths as paths

    sys.path.insert(0, str(paths.ROOT / "vla_lab/scripts"))
    calibration = json.loads(a.calibration.read_text())
    camera_profile = calibration["objects"][SOUP]
    seeds_used_to_fit = camera_profile["training_seeds"]
    if (calibration["task"] != TASK or len(seeds_used_to_fit) < 45
            or len(set(seeds_used_to_fit)) != len(seeds_used_to_fit)
            or not all(0 <= seed <= 9999 for seed in seeds_used_to_fit)):
        parser.error("T10 requires a camera profile fitted on distinct training seeds in 0..9999")
    seeds = json.loads((paths.ROOT / f"vla_lab/eval_seeds/{TASK}.json").read_text())["seeds"]
    assert seeds == list(range(100000, 100050))
    horizon = json.loads((paths.ROOT / "vla_lab/eval_horizons.json").read_text())[TASK]
    output = a.output / TASK
    output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(__file__).with_name("can_grasp_correction.py"),
               Path(__file__).with_name("can_position.py"), a.calibration,
               paths.ROOT / "vla_lab/scripts/sim_env.py"]
    signature_data = {"limit_m": a.limit_m, "horizon": horizon, "n_action_steps": CHUNK,
                      "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                      "checkpoint": str(a.policy_path.resolve()),
                      "checkpoint_files": {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                                           for p in sorted(a.policy_path.iterdir()) if p.is_file()}}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()

    paths.prepare_assets()
    import pinocchio  # noqa: F401
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
    try:
        evaluate(app, a, seeds[:a.episodes], horizon, output, camera_profile, signature)
    finally:
        app.close()


def evaluate(app, settings, seeds, horizon, output, camera_profile, signature):
    import numpy as np
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from kinematics import build_rby
    import rby1_format as rb
    import sim_env

    from can_grasp_correction import CanGraspCorrection
    from can_position import predict

    env = sim_env.TaskEnv(app, TASK, front_video_size=None)
    instruction = env.meta["Language Instruction"]
    arms, fingers = rb._idx(env.names)
    policy = SmolVLAPolicy.from_pretrained(str(settings.policy_path))
    from noise_ensemble import enable_noise_ensemble
    enable_noise_ensemble(policy, 16)
    print("Noise samples per action chunk: 16", flush=True)
    policy.to("cuda").eval()
    policy.config.n_action_steps = CHUNK
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(settings.policy_path),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    model = build_rby()
    result = []
    started = time.monotonic()
    for seed in seeds:
        path = output / f"episode_seed{seed}.npz"
        if path.exists():
            with np.load(path) as saved:
                rec = json.loads(str(saved["episode_record"]))
                if (str(saved["run_signature"]) != signature or rec["seed"] != seed or rec["task"] != TASK
                        or rec["success"] != bool(saved["success"])):
                    raise ValueError(f"Cannot resume an episode with changed settings: {path}")
                result.append(rec)
            continue
        env.reset(seed)
        policy.reset()
        torch.manual_seed(seed)
        start = time.monotonic()
        trajectory, actions, corrections = [], [], []
        self_contacts = {}
        fingerprint = {}
        success = False
        predicted = None
        correction = None
        for step in range(1, horizon + 1):
            env.success.update()
            if env.success.success_original:
                success = True
                break
            images, _ = env.capture()
            q = env.get_q()
            env.fk(q)
            row = {f"tcp_{side}": env.tcp(side)[0].tolist() for side in ("left", "right")}
            row.update({f"open_{side}": float(rb.opening(q, fingers, side)) for side in ("left", "right")})
            for name in (SOUP, "tomato_sauce", "basket"):
                row[name] = env.object_center(name)[:3].round(4).tolist()
            trajectory.append(row)
            if step == 1:
                initial = predict(images["first_person"], SOUP, camera_profile)
                correction = CanGraspCorrection(initial, settings.limit_m, model)
                fingerprint = {name: hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
                               for name, img in images.items()}
            chunk_index = (step - 1) % CHUNK
            if chunk_index == 0:
                batch = {"observation.state": torch.from_numpy(rb.state16(q[None], env.names)).float(),
                         "task": [instruction]}
                for camera, key in rb.CAMERA_KEYS.items():
                    img = torch.from_numpy(np.ascontiguousarray(images[camera])).permute(2, 0, 1).float() / 255.
                    batch[f"observation.images.{key}"] = img[None]
                with torch.inference_mode():
                    predicted = post(policy.predict_action_chunk(pre(batch))[0]).float().cpu().numpy()
            action = predicted[chunk_index].copy()
            correction.update(step, action, predicted[chunk_index:])
            if np.any(action[7:14] != predicted[chunk_index, 7:14]):
                corrections.append(step)
            actions.append(action)
            env.target[arms] = action[:14]
            env.grip_open["right"], env.grip_open["left"] = bool(action[14] > .5), bool(action[15] > .5)
            env.finger_step()
            env.apply(env.target.copy())
            for pair in env.self_contact:
                if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                    key = "|".join(pair)
                    self_contacts[key] = self_contacts.get(key, 0) + 1
        rec = {"task": TASK, "seed": seed, "success": success, "steps": step,
               "wall_seconds": round(time.monotonic() - start, 1),
               "self_contact_frames": self_contacts, "first_frame_fingerprints": fingerprint,
               "estimated_soup_xy_m": None if correction.position is None else correction.position.tolist(),
               "first_soup_close_step": correction.close_step, "corrected_left_arm_frames": len(corrections),
               "first_correction_frame": correction.first_application,
               "maximum_xy_correction_m": correction.maximum_achieved}
        temporary = path.with_suffix(".part")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, actions=np.asarray(actions), trace=[json.dumps(row) for row in trajectory],
                                landmarks="{}", success=success, episode_record=json.dumps(rec), run_signature=signature)
        temporary.replace(path)
        result.append(rec)
        print(f"[T10] seed {seed}: {'SUCCESS' if success else 'fail'} "
              f"({step} steps, {rec['wall_seconds']:.0f} s); left correction {correction.maximum_achieved:.3f}m", flush=True)
    summary = {"task": TASK, "episodes": len(result), "successes": sum(row["success"] for row in result),
               "n_action_steps": CHUNK, "horizon_steps": horizon, "policy_path": str(settings.policy_path),
               "soup_xy_limit_m": settings.limit_m, "wall_minutes": round((time.monotonic()-started)/60, 1)}
    for filename, data in (("episodes.json", result), ("summary.json", summary)):
        path = output / filename
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)


if __name__ == "__main__":
    main()
