"""Train and apply object localization from existing oracle RGB frames."""

from argparse import ArgumentParser
from itertools import islice
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_opening, label


BOWL_ROI = {"T1": (198, 355, 55, 220), "T2": (215, 350, 65, 230), "T7": (221, 336, 0, 102),
            "T8": (210, 349, 217, 370), "T9": (200, 370, 45, 245)}
LAYOUT_OBJECTS = {"T3": "ketchup", "T1": "bowl", "T2": "cookie_box", "T7": "bowl", "T8": "middle_bowl", "T9": "bowl"}


def color_features(image, task="T3"):
    if image.shape != (480, 640, 3):
        return None
    y0, y1, x0, x1 = (230, 370, 50, 220) if task == "T3" else BOWL_ROI[task]
    pixels = image[y0:y1, x0:x1].astype(np.float32)
    if task == "T3":
        red, green, blue = pixels.transpose(2, 0, 1)
        mask = (red > 2.1 * green) & (red > 2.1 * blue) & (red - blue > 30) & (red - green > 25) & (red > 35)
        area_range = (150, 2100)
    else:
        high = pixels.max(axis=2)
        low = pixels.min(axis=2)
        if task == "T2":
            mask = (high < 130) & (low > 25) & (high - low < 15)
        elif task == "T7":
            mask = (high < 130) & (low > 25) & (high - low < 16)
        else:
            mask = (high < 130) & (low > 12) & (high - low < 25)
        mask = binary_opening(mask, iterations=1)
        area_range = (800, 6500)
    components, _ = label(mask)
    areas = np.bincount(components.ravel())
    areas[0] = 0
    blob = int(areas.argmax())
    if not area_range[0] <= areas[blob] <= area_range[1]:
        return None
    rows, cols = np.where(components == blob)
    if rows.min() == 0 or cols.max() == mask.shape[1] - 1:
        return None
    if task != "T7" and (cols.min() == 0 or rows.max() == mask.shape[0] - 1):
        return None
    return np.array([1, (cols.mean() + x0) / 640, (rows.mean() + y0) / 480])


def predict(image, profile):
    features = color_features(image, profile.get("task", "T3"))
    if features is None:
        return None
    xy = features @ np.asarray(profile["coefficients"])
    lower, upper = np.asarray(profile["training_xy_bounds_m"])
    if np.any((xy < lower - .025) | (xy > upper + .025)):
        return None
    return xy


class GraspPositionCorrection:
    """Ramp a bounded XY correction around the closure that picks up the object."""

    def __init__(self, target_xy, limit, after_drawer=False, lookahead=12):
        self.target_xy = target_xy
        self.limit = limit
        self.after_drawer = after_drawer
        self.lookahead = lookahead
        self.closure = None
        self.closure_offset = None
        self.applied = np.zeros(2)
        self.closed_steps = 0
        self.open_steps = 0
        self.drawer_grasp_detected = False
        self.first_early_step = None
        self.early_frames = 0

    def update(self, step, action, queue, tcp_xy, precontact_pose=None):
        if self.target_xy is None or self.limit == 0:
            return self.applied
        closed = action[15] <= .5
        if self.closure is None:
            if self.after_drawer:
                eligible = self.drawer_grasp_detected and self.open_steps >= 35
                self.open_steps = 0 if closed else self.open_steps + 1
                self.closed_steps = self.closed_steps + 1 if closed else 0
                if self.closed_steps >= 12:
                    self.drawer_grasp_detected = True
                if not eligible:
                    return self.applied
            future = (0, action) if closed else next(((i, a) for i, a in enumerate(islice(queue, self.lookahead), 1)
                                                       if a[15] <= .5), None)
            desired = np.zeros(2)
            if future is not None:
                distance, close_action = future
                offset = self.target_xy - tcp_xy(close_action)
                magnitude = np.linalg.norm(offset)
                if .001 < magnitude <= .10:
                    desired = offset * (min(self.limit, magnitude) / magnitude) * min(1, (self.lookahead + 1 - distance) / 12)
            if future is None and precontact_pose is not None:
                xyz = precontact_pose(action)
                offset = self.target_xy - xyz[:2]
                magnitude = np.linalg.norm(offset)
                if .88 <= xyz[2] <= .96 and .004 < magnitude <= .115:
                    desired = offset * (min(self.limit, magnitude) / magnitude)
                    if self.first_early_step is None:
                        self.first_early_step = step
                    self.early_frames += 1
            if closed:
                self.closure = step
                self.closure_offset = desired
        else:
            desired = self.closure_offset * np.clip((30 - (step - self.closure)) / 18, 0, 1)
        delta = desired - self.applied
        rate = self.limit / 12
        self.applied += delta * min(1.0, rate / max(np.linalg.norm(delta), 1e-9))
        return self.applied


def train(source, output, task, grasp_offset_cm):
    from PIL import Image

    features, xy, seeds, reviewed = [], [], [], []
    for episode in sorted(source.glob("episode-*")):
        metadata = json.loads((episode / "episode.json").read_text())
        layout = json.loads((episode / "initial_state.json").read_text())["layout"]
        assert metadata["success_original"] and 0 <= layout["seed"] <= 9999
        reviewed.append(layout["seed"])
        with Image.open(episode / "first_person/000000.png") as frame:
            row = color_features(np.asarray(frame.convert("RGB")), task)
        if row is not None:
            target = layout["objects_robot_frame"][LAYOUT_OBJECTS[task]]
            features.append(row)
            xy.append([target["x"], target["y"]])
            seeds.append(layout["seed"])
    x, y = np.array(features), np.array(xy)
    assert len(set(reviewed)) == len(reviewed) == 50 and len(seeds) >= 45
    errors = []
    for i in range(len(x)):
        other = np.arange(len(x)) != i
        coef = np.linalg.lstsq(x[other], y[other], rcond=None)[0]
        errors.append(np.linalg.norm(x[i] @ coef - y[i]) * 100)
    profile = {"source": str(source), "task": task, "training_seeds": sorted(seeds),
               "rejected_training_seeds": sorted(set(reviewed) - set(seeds)),
               "grasp_offset_m": (np.asarray(grasp_offset_cm) / 100).tolist(),
               "training_xy_bounds_m": [y.min(axis=0).tolist(), y.max(axis=0).tolist()],
               "coefficients": np.linalg.lstsq(x, y, rcond=None)[0].tolist(),
               "oracle_leave_one_out_cm": dict(zip(["median", "p90", "max"], np.quantile(errors, [.5, .9, 1]).round(3).tolist()))}
    output.write_text(json.dumps(profile, indent=2) + "\n")
    print(profile["oracle_leave_one_out_cm"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=sorted(LAYOUT_OBJECTS), default="T3")
    parser.add_argument("--grasp-offset-cm", nargs=2, type=float, default=(0.0, 0.0))
    options = parser.parse_args()
    train(options.source, options.output, options.task, options.grasp_offset_cm)
