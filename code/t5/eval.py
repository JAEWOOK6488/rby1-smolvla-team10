"""Evaluate a SmolVLA checkpoint on one RB-Y1 task in Isaac Sim (headless), in the oracle's environment.

  ./vla_lab/eval_smolvla.sh --policy-path <RUN_FOLDER>/checkpoints/last/pretrained_model --output <EVAL_DIR>

Same scene, cameras, 15 fps control and success_original as collection. Each episode starts from a
fixed layout seed (vla_lab/eval_seeds/Txx.json) and ends at success_original or at the task horizon
(vla_lab/eval_horizons.json: 2 x the longest oracle demonstration). The policy sees the three camera
images, the 16-D RB-Y1 state and the task's language instruction, exactly like the training data, and
its 16-D action is applied as in the collector: arm joint targets directly, gripper 0/1 as the
open/close command of the slew-limited fingers.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

from gate import AngleGate
from door_rgb import estimate as estimate_door_angle
from hinge_motion import tangent_displacement

evaluator_root = Path(__file__).resolve().parents[1] / "core"
sys.path.insert(0, str(evaluator_root))
import project_paths as paths

TASKS = [f"T{i}" for i in range(1, 11)]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy-path", type=Path, required=True, help="<RUN_FOLDER>/checkpoints/<step|last>/pretrained_model")
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--output", type=Path, required=True, help="evaluation folder (one subfolder per task)")
p.add_argument("--episodes", type=int, default=50, help="first N seeds of the task's seed list")
p.add_argument("--seeds-dir", type=Path, default=paths.ROOT / "vla_lab/eval_seeds")
p.add_argument("--horizons", type=Path, default=paths.ROOT / "vla_lab/eval_horizons.json")
p.add_argument("--device", default="cuda")
p.add_argument("--no-video", action="store_true", help="do not keep one success and one failure video")
p.add_argument("--resume-no-video", action="store_true",
               help="reuse complete, signed per-seed results from an interrupted no-video evaluation")
p.add_argument("--n-action-steps", type=int, help="execute this many actions of each 50-step chunk before re-planning (default: checkpoint config)")
p.add_argument("--gripper-aware-chunking", action="store_true",
               help="replan sooner around predicted gripper changes, up to --n-action-steps actions")
p.add_argument("--grasp-feedback-chunking", action="store_true",
               help="use the measured T3 left-gripper opening to replan after closing")
p.add_argument("--t7-handle-retry", action="store_true",
               help="retry the first T7 handle grasp if the measured jaw width collapses after contact")
p.add_argument("--drawer-release-tail-m", type=float,
               help="delay the first T4 release by 12 frames and add this outward travel during the delay")
p.add_argument("--drawer-pull-gain", type=float,
               help="extend the first retained left-hand pull in T4/T7 by this fraction, capped at 3 cm")
p.add_argument("--t5-final-push-m", type=float,
               help="extend the final T5 door push in its observed direction, in metres")
p.add_argument("--t6-stove-release-hold", action="store_true",
               help="delay the T6 left-arm withdrawal until the first sustained grasp has opened")
p.add_argument("--explicit-chunk-reference", action="store_true",
               help="execute fixed chunks through the same queue and decoder as the adaptive policies")
p.add_argument("--preclose-replan", action="store_true",
               help="refresh the prediction immediately before a future gripper closure")
p.add_argument("--empty-grasp-replan", action="store_true",
               help="refresh an action chunk when either physical jaw closes without retaining an object")
p.add_argument("--pregrasp-slew-limit", type=float,
               help="cap T3 left joint target changes before first closure, in rad/s")
p.add_argument("--chunk-overlap-blend", type=int,
               help="blend arm targets over this many steps at the start of a new action chunk")
p.add_argument("--angle-gated-push", action="store_true")
p.add_argument("--tangent-push", action="store_true")
p.add_argument("--hinge-profile", type=Path)
p.add_argument("--door-profile", type=Path, required=True)
a = p.parse_args()
if a.task != "T5" or a.n_action_steps != 50 or a.t5_final_push_m != .02:
    p.error("This comparison requires T5, 50-step inference and a 2 cm push bound")
hinge_profile = None if a.hinge_profile is None else json.loads(a.hinge_profile.read_text())
if a.tangent_push and (hinge_profile is None or a.angle_gated_push):
    p.error("The tangent push requires fixed hinge geometry and excludes angle gating")
if hinge_profile is not None and (hinge_profile.get("task") != "T5" or len(hinge_profile.get("hinge_xy_m", [])) != 2):
    p.error("The hinge profile must contain the two fixed T5 hinge coordinates")
door_profile = json.loads(a.door_profile.read_text())
seeds_used = door_profile["training_seeds"]
if (door_profile["task"] != "T5" or len(set(seeds_used)) != 50
        or not all(0 <= seed <= 9999 for seed in seeds_used)):
    p.error("T5 door profile must be fit on 50 distinct training seeds")
if a.t5_final_push_m is not None and not (a.task == "T5" and 0 < a.t5_final_push_m <= .03):
    p.error("--t5-final-push-m requires T5 and an extension in (0, .03] metres")
if a.t6_stove_release_hold and a.task != "T6":
    p.error("--t6-stove-release-hold requires task T6")
if a.resume_no_video and not a.no_video:
    p.error("--resume-no-video requires --no-video")
if a.t7_handle_retry and (
    a.task != "T7" or a.n_action_steps is None or a.preclose_replan or a.empty_grasp_replan
    or a.chunk_overlap_blend is not None or a.gripper_aware_chunking or a.grasp_feedback_chunking
    or a.drawer_pull_gain is not None or a.explicit_chunk_reference
):
    p.error("--t7-handle-retry requires T7, explicit --n-action-steps and no other motion or chunking option")
if a.drawer_release_tail_m is not None and (
    a.task != "T4" or not 0.0 <= a.drawer_release_tail_m <= .04 or a.drawer_pull_gain is not None
):
    p.error("--drawer-release-tail-m requires T4, an offset in 0..0.04 m and no drawer-pull gain")
if a.drawer_pull_gain is not None and (
    a.task not in ("T4","T7") or not 0 < a.drawer_pull_gain <= .5
):
    p.error("--drawer-pull-gain requires T4 or T7 and a gain in (0, 0.5]")
if a.explicit_chunk_reference and (
    a.n_action_steps is None or a.gripper_aware_chunking or a.grasp_feedback_chunking
    or a.chunk_overlap_blend is not None or a.preclose_replan or a.empty_grasp_replan
):
    p.error("--explicit-chunk-reference requires explicit --n-action-steps and no adaptive chunking mode")
if a.preclose_replan and (
    not 9 <= (a.n_action_steps or 0) <= 50 or a.gripper_aware_chunking
    or a.grasp_feedback_chunking or a.chunk_overlap_blend is not None or a.empty_grasp_replan
):
    p.error("--preclose-replan requires explicit --n-action-steps in 9..50 and no other chunking mode")
if a.empty_grasp_replan and (
    not 8 <= (a.n_action_steps or 0) <= 50 or a.gripper_aware_chunking
    or a.grasp_feedback_chunking or a.chunk_overlap_blend is not None
):
    p.error("--empty-grasp-replan requires explicit --n-action-steps in 8..50 and no other chunking mode")
if a.gripper_aware_chunking and not (a.n_action_steps and 10 <= a.n_action_steps <= 50):
    p.error("--gripper-aware-chunking requires --n-action-steps in 10..50")
if a.grasp_feedback_chunking and (a.task != "T3" or a.n_action_steps != 15 or a.gripper_aware_chunking):
    p.error("--grasp-feedback-chunking requires T3 and --n-action-steps 15 without --gripper-aware-chunking")
if a.pregrasp_slew_limit is not None and not (a.task == "T3" and 0 < a.pregrasp_slew_limit <= 5):
    p.error("--pregrasp-slew-limit requires T3 and a limit in (0, 5] rad/s")
if a.chunk_overlap_blend is not None and (
    a.gripper_aware_chunking or a.grasp_feedback_chunking or a.pregrasp_slew_limit is not None
    or not a.n_action_steps or not 0 < a.chunk_overlap_blend <= min(a.n_action_steps, 50 - a.n_action_steps)
):
    p.error("--chunk-overlap-blend requires fixed --n-action-steps and enough overlapping steps")

seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"][: a.episodes]
horizon = int(json.loads(a.horizons.read_text())[a.task])
out = (a.output.expanduser().resolve() / a.task)
out.mkdir(parents=True, exist_ok=True)
profile = {key: value for key, value in vars(a).items()
           if key not in {"output","seeds_dir","horizons","episodes","resume_no_video","door_profile","hinge_profile"}}
profile["policy_path"] = str(a.policy_path.resolve())
profile["horizon_steps"] = horizon
source_files = ["eval_smolvla.py", "sim_env.py", "drawer_handle_retry.py"]
if a.t5_final_push_m is not None:
    source_files.append("microwave_push.py")
if a.t6_stove_release_hold:
    source_files.append("stove_release_hold.py")
source_paths = {name: evaluator_root / name for name in source_files}
source_paths["eval_smolvla.py"] = Path(__file__)
for name in ("gate.py", "door_rgb.py", "hinge_motion.py"):
    source_paths[name] = Path(__file__).with_name(name)
source_paths["door_profile"] = a.door_profile
if a.hinge_profile is not None:
    source_paths["hinge_profile"] = a.hinge_profile
profile["evaluator_sources"] = {
    name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in source_paths.items()
}
profile["checkpoint_files"] = {
    f.name: [f.stat().st_size, f.stat().st_mtime_ns]
    for f in sorted(a.policy_path.glob("*")) if f.is_file()
}
run_signature = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
paths.prepare_assets()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
hinge_xy = None if hinge_profile is None else np.asarray(hinge_profile["hinge_xy_m"], dtype=float)
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import sim_env
from video import Mp4Writer
from drawer_handle_retry import DrawerHandleRetry
from stove_release_hold import StoveReleaseHold
from microwave_push import MicrowavePush

env = sim_env.TaskEnv(app, a.task, front_video_size=None if a.no_video else (960, 540))
instruction = env.meta["Language Instruction"]
arm_idx, _ = R._idx(env.names)
left_arm = env.arms["left"]
left_velocity_indices = env.qidx[left_arm]
t_load = time.monotonic()
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path))
from noise_ensemble import enable_noise_ensemble
enable_noise_ensemble(policy, 16)
print("Noise samples per action chunk: 16", flush=True)
policy.to(a.device).eval()
if a.n_action_steps:
    policy.config.n_action_steps = a.n_action_steps
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
print(f"POLICY {a.policy_path} loaded in {time.monotonic() - t_load:.1f} s; chunk {policy.config.chunk_size}, "
      f"n_action_steps {policy.config.n_action_steps}; gripper-aware {a.gripper_aware_chunking}; "
      f"grasp-feedback {a.grasp_feedback_chunking}; "
      f"overlap blend {a.chunk_overlap_blend}; empty-grasp replan {a.empty_grasp_replan}; "
      f"horizon {horizon} steps", flush=True)


def gripper_aware_length(actions, current_open):
    """Re-observe shortly after the next jaw change without a one-step replan loop."""
    jaw_open = actions[:, 14:16] > 0.5
    changes = np.flatnonzero(np.any(jaw_open != current_open, axis=1))
    if len(changes):
        return min(len(actions), max(10, int(changes[0]) + 4))
    return len(actions)


def grasp_feedback_length(actions, closed_steps, opening):
    """After finger settling, give stable holds longer chunks and empty closures shorter ones."""
    if closed_steps < 12:
        return 15
    length = 25 if 0.20 <= opening <= 0.80 else 8
    releases = np.flatnonzero(actions[:length, 15] > 0.5)
    return int(releases[0]) + 1 if len(releases) else length


def blend_overlapping_arm_targets(current, previous, elapsed, width):
    """Fade from the older forecast without postponing a new gripper command."""
    older = previous[elapsed:elapsed + width]
    newer = current[:width]
    agree = np.all((older[:, 14:16] > 0.5) == (newer[:, 14:16] > 0.5), axis=1)
    weight = (0.6 * (1 - np.arange(width) / width) * np.logical_and.accumulate(agree))[:, None]
    newer[:, :14] = weight * older[:, :14] + (1 - weight) * newer[:, :14]


def translate_right_push(act, displacement, hinge=None):
    """Offset the planned right-hand target while preserving its orientation."""
    targets = env.target.copy()
    targets[arm_idx] = act[:14]
    positions = env.arms["right"]
    velocities = env.qidx[positions]
    env.fk(targets)
    origin, rotation = env.tcp("right")
    if hinge is not None:
        displacement = tangent_displacement(origin, hinge, displacement)
        if displacement is None:
            return 0.
    goal = origin + displacement
    regularizer = .015**2 * np.eye(6)
    for _ in range(5):
        env.fk(targets)
        point, current_rotation = env.tcp("right")
        error = np.r_[goal - point, pinocchio.log3(rotation @ current_rotation.T)]
        if np.linalg.norm(error) < .0003:
            break
        jacobian = pinocchio.getFrameJacobian(
            env.model.model, env.model.data, env.model.frame["right"],
            pinocchio.LOCAL_WORLD_ALIGNED,
        )[:, velocities]
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + regularizer, error)
        targets[positions] = np.clip(
            targets[positions] + np.clip(step, -.06, .06),
            env.limits[positions, 0], env.limits[positions, 1],
        )
    env.fk(targets)
    achieved, orientation = env.tcp("right")
    if hinge is not None:
        distance = np.linalg.norm(achieved - origin)
        limit = np.linalg.norm(displacement)
        if distance > limit:
            scale = .98 * limit / distance
            targets[positions] = act[:7] + scale * (targets[positions] - act[:7])
            env.fk(targets)
            achieved, orientation = env.tcp("right")
            if np.linalg.norm(achieved - origin) > limit:
                return 0.
    if np.linalg.norm(goal - achieved) <= .004 and np.linalg.norm(pinocchio.log3(rotation @ orientation.T)) <= .06:
        act[:7] = targets[positions]
        return float(np.linalg.norm(achieved - origin))
    return 0.


def translate_left_outward(act, extension=None, start_x=None):
    """Use joint kinematics to add a bounded outward displacement to the policy target."""
    targets = env.target.copy()
    targets[arm_idx] = act[:14]
    env.fk(targets)
    p0, rotation = env.tcp("left")
    if extension is None:
        extension = min(.03, a.drawer_pull_gain * max(0.0, start_x-p0[0]-.02))
    if extension <= .0005:
        return 0.0
    goal = p0 - np.array([extension,0.,0.])
    for _ in range(5):
        env.fk(targets)
        point, current_rotation = env.tcp("left")
        error = np.r_[goal-point, pinocchio.log3(rotation @ current_rotation.T)]
        if np.linalg.norm(error) < .0003:
            break
        jac = pinocchio.getFrameJacobian(env.model.model, env.model.data, env.model.frame["left"],
                                         pinocchio.LOCAL_WORLD_ALIGNED)[:, left_velocity_indices]
        step = jac.T @ np.linalg.solve(jac@jac.T + .015**2*np.eye(6), error)
        targets[left_arm] = np.clip(targets[left_arm] + np.clip(step,-.06,.06),
                                    env.limits[left_arm,0], env.limits[left_arm,1])
    env.fk(targets)
    achieved = p0[0]-env.tcp("left")[0][0]
    if achieved > 0:
        act[7:14] = targets[left_arm]
    return float(max(0.,achieved))


def observation(first_frame=False):
    images, _ = env.capture()
    q = env.get_q()
    batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        img = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{key}"] = img[None]
    fingerprints = {}
    if first_frame:
        fingerprints = {name: hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
                        for name, rgb in images.items()}
    return batch, q, fingerprints


def trace_row(q):
    """Observable signals for the failure analysis: TCPs, gripper openings, object centres, fixture joints."""
    env.fk(q)
    row = {"tcp_left": env.tcp("left")[0].tolist(), "tcp_right": env.tcp("right")[0].tolist(),
           "open_right": float(R.opening(q, R._idx(env.names)[1], "right")), "open_left": float(R.opening(q, R._idx(env.names)[1], "left"))}
    for o in env.meta["objects"]:
        try:
            row[o["name"]] = env.object_center(o["name"])[:3].round(4).tolist()
        except Exception:
            pass
    for k in env.success.arts:
        for n, v in env.fixture_joints(k).items():
            if abs(v) > 1e-4 or "Drawer" in n or "micro" in n or "knob" in n:
                row[n] = round(float(v), 4)
    return row


LANDMARKS = {"T4": [("handle", "Drawer001")], "T7": [("handle", "Drawer001")], "T9": [("handle", "Drawer003")],
             "T5": [("handle", "Microwave089_door")]}


def landmarks():
    """Ground-truth targets at reset (robot frame) used by the failure analysis."""
    out = {}
    for name, link in LANDMARKS.get(a.task, []):
        out[name] = env.handle_point(link).round(4).tolist()
    if a.task == "T6":
        out["knob"] = env.knob_center().round(4).tolist()
    return out


results = []
kept = {"success": None, "failure": None}
t_all = time.monotonic()
for i, seed in enumerate(seeds):
    episode_path = out / f"episode_seed{seed}.npz"
    if a.resume_no_video and episode_path.exists():
        with np.load(episode_path) as saved:
            if "run_signature" not in saved or str(saved["run_signature"]) != run_signature:
                raise SystemExit(f"Can't resume: previous evaluation settings were different or unsigned in {episode_path}")
            record = json.loads(str(saved["episode_record"]))
            if record["seed"] != seed or record["task"] != a.task or bool(saved["success"]) != record["success"]:
                raise SystemExit(f"Can't resume: saved episode metadata differs in {episode_path}")
        results.append(record)
        print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: reused completed result", flush=True)
        continue
    env.reset(seed)
    marks = landmarks()
    policy.reset()
    torch.manual_seed(seed)
    writer = None
    if not a.no_video and (kept["success"] is None or kept["failure"] is None):
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS)
    t0 = time.monotonic()
    success, steps, trace, actions = False, 0, [], []
    action_queue = deque()
    segment_lengths = []
    previous_chunk = None
    handle_retry = DrawerHandleRetry() if a.t7_handle_retry else None
    stove_hold = StoveReleaseHold() if a.t6_stove_release_hold else None
    microwave_push = MicrowavePush(a.t5_final_push_m) if a.t5_final_push_m is not None else None
    door_gate = AngleGate()
    max_microwave_extension = 0.
    jaw_closed_steps = np.zeros(2, dtype=int)
    was_empty = np.zeros(2, dtype=bool)
    empty_replans = 0
    refreshed_preclose = False
    preclose_replans = 0
    first_pull_start_x = None
    first_pull_finished = False
    first_release_step = None
    max_pull_extension = 0.0
    closed_steps = 0
    has_closed = False
    limited_approach_steps = 0
    first_frame_fingerprints = {}
    self_contact = {}  # "link|link" -> frames in contact (PhysX contact report; fingers of one hand excluded)
    for steps in range(1, horizon + 1):
        env.success.update()
        if env.success.success_original:
            success = True
            break
        batch, q, fingerprints = observation(first_frame=steps == 1)
        if fingerprints:
            first_frame_fingerprints = fingerprints
        sample = trace_row(q)
        trace.append(sample)
        if a.empty_grasp_replan:
            opening = np.array([sample["open_right"], sample["open_left"]])
            empty = (jaw_closed_steps >= 14) & (jaw_closed_steps <= 44) & (opening <= .13)
            if np.any(empty & ~was_empty):
                empty_replans += 1
                action_queue.clear()
            was_empty = empty
        retry_action = (handle_retry.target(steps, closed_steps, sample["open_left"], q[left_arm])
                        if handle_retry is not None else None)
        with torch.inference_mode():
            if retry_action is not None:
                action_queue.clear()
                left_target, jaw_open = retry_action
                act = np.r_[env.target[arm_idx], env.grip_open["right"], jaw_open]
                act[7:14] = left_target
            elif (a.gripper_aware_chunking or a.grasp_feedback_chunking or a.chunk_overlap_blend
                    or a.empty_grasp_replan or a.preclose_replan or a.explicit_chunk_reference or a.t7_handle_retry):
                if not action_queue or (a.grasp_feedback_chunking and closed_steps == 12):
                    action_queue.clear()
                    if a.chunk_overlap_blend:
                        max_actions = policy.config.chunk_size
                    else:
                        max_actions = 25 if a.grasp_feedback_chunking else a.n_action_steps
                    if a.grasp_feedback_chunking:
                        opening = float(batch["observation.state"][0, 15])
                    predicted = policy.predict_action_chunk(pre(batch))[0, :max_actions]
                    decoded = post(predicted).float().cpu().numpy()
                    if a.grasp_feedback_chunking:
                        length = grasp_feedback_length(decoded, closed_steps, opening)
                    elif a.gripper_aware_chunking:
                        length = gripper_aware_length(decoded, [env.grip_open["right"], env.grip_open["left"]])
                    elif a.empty_grasp_replan:
                        length = min(8, a.n_action_steps) if np.any(empty) else a.n_action_steps
                    elif a.preclose_replan:
                        current_open = np.array([env.grip_open["right"], env.grip_open["left"]])
                        closing = np.flatnonzero(np.any((decoded[:,14:16] <= .5) & current_open, axis=1))
                        length = a.n_action_steps
                        if len(closing) and 8 <= closing[0] < length and not refreshed_preclose:
                            length = int(closing[0])
                            refreshed_preclose = True
                            preclose_replans += 1
                        else:
                            # Allow the next predicted closure instead of repeatedly interrupting it.
                            refreshed_preclose = False
                    elif a.explicit_chunk_reference or a.t7_handle_retry:
                        length = a.n_action_steps
                    else:
                        length = a.n_action_steps
                        if previous_chunk is not None:
                            blend_overlapping_arm_targets(decoded, previous_chunk, length, a.chunk_overlap_blend)
                        previous_chunk = decoded
                    segment_lengths.append(length)
                    action_queue.extend(decoded[:length])
                act = action_queue.popleft()
            else:
                act = post(policy.select_action(pre(batch))).float().cpu().numpy().reshape(-1)
        if a.pregrasp_slew_limit is not None and not has_closed:
            previous = env.target[arm_idx[7:14]]
            step_limit = a.pregrasp_slew_limit / sim_env.FPS
            limited_approach_steps += int(np.any(np.abs(act[7:14] - previous) > step_limit))
            act[7:14] = np.clip(act[7:14], previous - step_limit, previous + step_limit)
        if a.drawer_pull_gain is not None and not first_pull_finished:
            if act[15] <= .5:
                if first_pull_start_x is None:
                    first_pull_start_x = sample["tcp_left"][0]
                if closed_steps >= 10 and .12 <= sample["open_left"] <= .9:
                    max_pull_extension = max(max_pull_extension, translate_left_outward(act, start_x=first_pull_start_x))
            elif first_pull_start_x is not None:
                first_pull_finished = True
        if a.drawer_release_tail_m is not None:
            if first_release_step is None and closed_steps > 0 and act[15] > .5:
                first_release_step = steps
            if first_release_step is not None:
                elapsed = steps-first_release_step
                if elapsed < 28:
                    if elapsed < 12:
                        act[15] = 0.0
                    fraction = (elapsed+1)/12 if elapsed < 12 else max(0.0, 1-(elapsed+1-12)/16)
                    max_pull_extension = max(max_pull_extension,
                        translate_left_outward(act, extension=a.drawer_release_tail_m*fraction))
        if microwave_push is not None:
            offset = microwave_push.update(steps, sample["tcp_right"], act[14] > .5)
            if offset is not None:
                elapsed = steps - microwave_push.start_step
                angle = None
                if elapsed >= 12 and elapsed % 3 == 0:
                    front = (batch["observation.images.front"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    angle = estimate_door_angle(front, door_profile)
                gain = door_gate.update(elapsed, angle)
                if a.angle_gated_push and gain > 0.:
                    max_microwave_extension = max(max_microwave_extension, translate_right_push(act, offset * gain))
                if a.tangent_push:
                    max_microwave_extension = max(max_microwave_extension, translate_right_push(act, offset, hinge_xy))
        if stove_hold is not None:
            act[7:14] = stove_hold.update(steps, act[7:14], env.target[arm_idx[7:14]],
                                         act[15] > .5, closed_steps, sample["open_left"])
        actions.append(act.tolist())
        env.target[arm_idx] = act[:14]
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        has_closed = has_closed or not env.grip_open["left"]
        closed_steps = 0 if env.grip_open["left"] else closed_steps + 1
        if a.empty_grasp_replan:
            jaw_closed_steps = np.where(act[14:16] > .5, 0, jaw_closed_steps+1)
        env.finger_step()
        if writer is not None:
            writer.frame(env.front_image(), f"{a.task} seed {seed} | step {steps}/{horizon} | t={env.time:5.1f}s")
        env.apply(env.target.copy())
        for pair in env.self_contact:
            if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                self_contact["|".join(pair)] = self_contact.get("|".join(pair), 0) + 1
    wall = time.monotonic() - t0
    rec = {"task": a.task, "seed": seed, "success": success, "steps": steps, "sim_seconds": round(steps / sim_env.FPS, 2),
           "wall_seconds": round(wall, 1), "self_contact_frames": self_contact,
           "first_frame_fingerprints": first_frame_fingerprints}
    if a.gripper_aware_chunking or a.grasp_feedback_chunking:
        rec["planned_segment_lengths"] = segment_lengths
    if handle_retry is not None:
        rec["handle_retry_step"] = handle_retry.retry_step
    if microwave_push is not None:
        rec["microwave_push_start_step"] = microwave_push.start_step
        rec["max_microwave_extension_m"] = max_microwave_extension
        rec["door_gate_deg"] = door_gate.decision_deg
    if stove_hold is not None:
        rec["stove_release_hold_start_step"] = stove_hold.start_step
        rec["stove_release_hold_frames"] = stove_hold.held_frames
    if a.drawer_release_tail_m is not None:
        rec["original_release_step"] = first_release_step
    if a.drawer_pull_gain is not None or a.drawer_release_tail_m is not None:
        rec["max_drawer_pull_extension_m"] = max_pull_extension
    if a.explicit_chunk_reference:
        rec["planned_segment_lengths"] = segment_lengths
    if a.preclose_replan:
        rec["preclose_replans"] = preclose_replans
        rec["planned_segment_lengths"] = segment_lengths
    if a.empty_grasp_replan:
        rec["empty_replans"] = empty_replans
        rec["planned_segment_lengths"] = segment_lengths
    if a.pregrasp_slew_limit is not None:
        rec["limited_approach_steps"] = limited_approach_steps
    results.append(rec)
    temporary = episode_path.with_suffix(".npz.part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, actions=np.array(actions, dtype=np.float32),
                            trace=np.array([json.dumps(r) for r in trace]),
                            landmarks=json.dumps(marks), success=success,
                            episode_record=json.dumps(rec), run_signature=run_signature)
    temporary.replace(episode_path)
    if writer is not None:
        writer.close()
        key = "success" if success else "failure"
        if kept[key] is None and writer.path.exists():
            dest = out / f"{a.task}_{key}_seed{seed}.mp4"
            writer.path.replace(dest)
            kept[key] = dest.name
        elif writer.path.exists():
            writer.path.unlink()
    done = sum(r["success"] for r in results)
    print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: {'SUCCESS' if success else 'fail'} "
          f"({steps} steps, {wall:.0f} s) | {done}/{i + 1}", flush=True)

summary = {"task": a.task, "instruction": instruction, "policy_path": str(a.policy_path), "episodes": len(results),
           "successes": sum(r["success"] for r in results),
           "n_action_steps": policy.config.n_action_steps, "gripper_aware_chunking": a.gripper_aware_chunking,
           "grasp_feedback_chunking": a.grasp_feedback_chunking,
           "empty_grasp_replan": a.empty_grasp_replan,
           "preclose_replan": a.preclose_replan,
           "explicit_chunk_reference": a.explicit_chunk_reference,
           "drawer_pull_gain": a.drawer_pull_gain,
           "drawer_release_tail_m": a.drawer_release_tail_m,
           "t7_handle_retry": a.t7_handle_retry,
           "t5_final_push_m": a.t5_final_push_m,
           "t6_stove_release_hold": a.t6_stove_release_hold,
           "pregrasp_slew_limit": a.pregrasp_slew_limit,
           "chunk_overlap_blend": a.chunk_overlap_blend,
           "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in results), "horizon_steps": horizon, "seeds": [seeds[0], seeds[-1]],
           "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "videos": kept}
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()
