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

evaluator_dir = Path(__file__).resolve().parents[1] / "core"
sys.path.insert(0, str(evaluator_dir))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "drawer_vision"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "t8"))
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
p.add_argument("--retry-inward-m", type=float, required=True, choices=(0., .045))
p.add_argument("--drawer-vision-profile", type=Path, required=True)
p.add_argument("--vision-early-slip", action="store_true")
p.add_argument("--bowl-alignment-profile", type=Path, required=True)
p.add_argument("--bowl-alignment", action="store_true")
p.add_argument("--bowl-depth-cap", action="store_true")
a = p.parse_args()
if a.vision_early_slip and a.retry_inward_m != .045:
    p.error("This experiment compares trigger timing with the same 4.5 cm retry motion")
vision_profile = json.loads(a.drawer_vision_profile.read_text())
bowl_profile = json.loads(a.bowl_alignment_profile.read_text())
if a.bowl_depth_cap and not a.bowl_alignment:
    p.error("Bowl depth cap requires bowl alignment")
if a.bowl_alignment and not a.vision_early_slip:
    p.error("Bowl alignment is evaluated on top of the same early drawer recovery")
if a.task != "T7" or a.n_action_steps != 50 or (a.retry_inward_m > 0 and not a.t7_handle_retry):
    p.error("The T7 retry-depth study requires 50 steps and a retry for a nonzero inward offset")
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
           if key not in {"output","seeds_dir","horizons","episodes","resume_no_video","drawer_vision_profile","bowl_alignment_profile"}}
profile["policy_path"] = str(a.policy_path.resolve())
profile["horizon_steps"] = horizon
profile["evaluator_sources"] = {
    source.name: hashlib.sha256(source.read_bytes()).hexdigest()
    for source in (Path(__file__), Path(__file__).with_name("bowl_position.py"), Path(__file__).with_name("depth_cap.py"),
                   Path(__file__).resolve().parents[1] / "drawer_vision/early_slip_retry.py",
                   Path(__file__).resolve().parents[1] / "drawer_vision/drawer_opening_rgb.py", a.drawer_vision_profile,
                   Path(__file__).resolve().parents[1] / "t8/camera_xy.py", a.bowl_alignment_profile,
                   evaluator_dir / "sim_env.py", evaluator_dir / "drawer_handle_retry.py")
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
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import sim_env
from video import Mp4Writer
from early_slip_retry import MAX_OPENING_M, SlipCue, VisionAwareHandleRetry
from drawer_opening_rgb import estimate as estimate_drawer_opening
from bowl_position import BowlPositionCorrection
from depth_cap import BowlDepthCap
from camera_xy import predict as estimate_bowl_xy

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


def nominal_left_xyz(act):
    targets = env.target.copy()
    targets[arm_idx] = act[:14]
    env.fk(targets)
    return env.tcp("left")[0]


def nominal_left_xy(act):
    return nominal_left_xyz(act)[:2]


def translate_left_outward(act, extension=None, start_x=None, offset_xy=None):
    """Use joint kinematics to add a bounded outward displacement to the policy target."""
    targets = env.target.copy()
    targets[arm_idx] = act[:14]
    env.fk(targets)
    p0, rotation = env.tcp("left")
    if offset_xy is None:
        if extension is None:
            extension = min(.03, a.drawer_pull_gain * max(0.0, start_x-p0[0]-.02))
        offset_xy = np.array([-extension, 0.])
    magnitude = np.linalg.norm(offset_xy)
    if magnitude <= .0005:
        return 0.0
    goal = p0 + np.r_[offset_xy, 0.]
    direction = offset_xy / magnitude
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
    achieved = float(direction @ (env.tcp("left")[0][:2] - p0[:2]))
    if 0 < achieved <= magnitude * 1.08:
        act[7:14] = targets[left_arm]
        return float(achieved)
    return 0.0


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
    handle_retry = VisionAwareHandleRetry() if a.t7_handle_retry else None
    slip_cue = SlipCue() if a.vision_early_slip else None
    vision_cue_history = []
    retry_trigger = None
    bowl_adjust = None
    depth_cap = BowlDepthCap() if a.bowl_depth_cap else None
    depth_drawer_ready = False
    bowl_gate_m = None
    bowl_gate_decided = False
    max_bowl_adjust_m = 0.0
    first_bowl_adjust_step = None
    jaw_closed_steps = np.zeros(2, dtype=int)
    was_empty = np.zeros(2, dtype=bool)
    empty_replans = 0
    refreshed_preclose = False
    preclose_replans = 0
    first_pull_start_x = None
    first_pull_finished = False
    first_release_step = None
    max_pull_extension = 0.0
    retry_inward_achieved = 0.0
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
            if a.bowl_alignment:
                front = (batch["observation.images.front"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                bowl_xy = estimate_bowl_xy(front, bowl_profile)
                if bowl_xy is not None:
                    bowl_target = bowl_xy + np.array(bowl_profile["grasp_offset_m"])
                    bowl_adjust = BowlPositionCorrection(bowl_target, .055)
        sample = trace_row(q)
        trace.append(sample)
        if a.empty_grasp_replan:
            opening = np.array([sample["open_right"], sample["open_left"]])
            empty = (jaw_closed_steps >= 14) & (jaw_closed_steps <= 44) & (opening <= .13)
            if np.any(empty & ~was_empty):
                empty_replans += 1
                action_queue.clear()
            was_empty = empty
        early_slip = False
        if (slip_cue is not None and handle_retry.retry_step is None and not handle_retry.first_grasp_finished
                and slip_cue.seen(closed_steps, sample["open_left"], sample["tcp_left"][0])):
            front = (batch["observation.images.front"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            opening = estimate_drawer_opening(front, vision_profile)
            vision_cue_history.append({"step": steps, "estimated_opening_m": opening})
            early_slip = opening is not None and opening < MAX_OPENING_M
        retry_action = (handle_retry.target(steps, closed_steps, sample["open_left"], q[left_arm], early_slip)
                        if handle_retry is not None else None)
        if handle_retry is not None and handle_retry.retry_step == steps:
            retry_trigger = "early_vision" if early_slip else "jaw_width"
        with torch.inference_mode():
            if retry_action is not None:
                action_queue.clear()
                left_target, jaw_open = retry_action
                act = np.r_[env.target[arm_idx], env.grip_open["right"], jaw_open]
                act[7:14] = left_target
                elapsed = steps - handle_retry.retry_step
                if a.retry_inward_m > 0 and 15 <= elapsed < 48:
                    progress = min(1.0, (elapsed - 14) / 14)
                    ease = progress * progress * (3.0 - 2.0 * progress)
                    retry_inward_achieved = max(retry_inward_achieved, translate_left_outward(act, extension=-a.retry_inward_m * ease))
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
        if bowl_adjust is not None:
            offset_xy = bowl_adjust.update(steps, act, action_queue, nominal_left_xy).copy()
            if np.linalg.norm(offset_xy) > .0005 and not bowl_gate_decided:
                front = (batch["observation.images.front"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                bowl_gate_m = estimate_drawer_opening(front, vision_profile)
                bowl_gate_decided = True
            if bowl_gate_m is None or bowl_gate_m < MAX_OPENING_M:
                offset_xy[:] = 0.
            if depth_cap is not None:
                nominal_xyz = nominal_left_xyz(act)
                if not depth_drawer_ready and steps % 3 == 0 and depth_cap.in_approach_region(
                        steps, nominal_xyz, bowl_adjust, nominal_xyz[1] + offset_xy[1]):
                    front = (batch["observation.images.front"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    estimated = estimate_drawer_opening(front, vision_profile)
                    depth_drawer_ready = estimated is not None and estimated >= MAX_OPENING_M
                offset_xy[0] += depth_cap.update(steps, act[15] > .5, nominal_xyz,
                                                 bowl_adjust, offset_xy, depth_drawer_ready)
            if np.linalg.norm(offset_xy) > .0005:
                achieved = translate_left_outward(act, offset_xy=offset_xy)
                if achieved > .0005 and first_bowl_adjust_step is None:
                    first_bowl_adjust_step = steps
                max_bowl_adjust_m = max(max_bowl_adjust_m, achieved)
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
        rec["retry_inward_achieved_m"] = retry_inward_achieved
        rec["retry_trigger"] = retry_trigger
        rec["early_vision_cues"] = vision_cue_history
    rec["drawer_opening_at_bowl_alignment_m"] = bowl_gate_m
    if depth_cap is not None:
        rec["depth_cap_first_step"] = depth_cap.first_step
        rec["depth_cap_max_offset_m"] = depth_cap.max_offset
    rec["max_bowl_alignment_m"] = max_bowl_adjust_m
    rec["first_bowl_alignment_step"] = first_bowl_adjust_step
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
           "retry_inward_m": a.retry_inward_m,
           "vision_early_slip": a.vision_early_slip,
           "bowl_alignment": a.bowl_alignment,
           "bowl_alignment_lookahead": 36 if a.bowl_alignment else 0,
           "pregrasp_slew_limit": a.pregrasp_slew_limit,
           "chunk_overlap_blend": a.chunk_overlap_blend,
           "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in results), "horizon_steps": horizon, "seeds": [seeds[0], seeds[-1]],
           "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "videos": kept}
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()
