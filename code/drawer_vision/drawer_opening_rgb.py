"""Calibrate a T7 drawer-opening estimate using the original oracle front camera."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image


CROP = (181, 154, 331, 361)
SIZE = (16, 22)
JOINT = "StorageFurniture136_Drawer001_joint"
TRAVEL_M = .2296
RIDGE = .05


def features(image):
    if image.shape != (480, 640, 3):
        raise ValueError(f"Expected 640 by 480 front RGB image, got {image.shape}")
    coarse = Image.fromarray(image).crop(CROP).resize(SIZE, Image.Resampling.BILINEAR)
    red, green, blue = np.asarray(coarse, dtype=np.float32).transpose(2, 0, 1) / 255
    return np.concatenate((.5 * red.ravel(), (red-green).ravel(), (green-blue).ravel()))


def estimate(image, calibration):
    row = features(image)
    centered = row - calibration["center"]
    if np.linalg.norm(centered) > calibration["valid_feature_radius"]:
        return None
    value = float(centered @ calibration["coefficients"] + calibration["mean_opening_m"])
    return float(np.clip(value, 0, TRAVEL_M))


def samples(source):
    for path in sorted(source.glob("episode-*")):
        meta = json.loads((path / "episode.json").read_text())
        layout = json.loads((path / "initial_state.json").read_text())["layout"]
        seed = layout["seed"]
        assert meta["success_original"] and meta["task"] == "T7" and meta["fps"] == 15
        assert 0 <= seed <= 9999
        bins = defaultdict(list)
        with (path / "success_state.jsonl").open() as trajectory:
            for line in trajectory:
                row = json.loads(line)
                step = row["step"]
                if step > 225:
                    break
                if step % 2:
                    continue
                state = row["articulations"]["storage_furniture_right_group_1"]["data"]
                opening = float(np.clip(state["joint_pos"][0][state["joint_names"].index(JOINT)], 0, TRAVEL_M))
                bins[round(opening / .02)].append((step, opening))
        for values in bins.values():
            for step, opening in sorted({values[len(values)//3], values[len(values)*2//3]}):
                with Image.open(path / f"first_person/{step:06d}.png") as image:
                    yield seed, step, opening, features(np.asarray(image.convert("RGB")))


def fit(x, y):
    center = x.mean(axis=0)
    mean_y = y.mean()
    centered = x - center
    dual = np.linalg.solve(centered @ centered.T + RIDGE * np.eye(len(x)), y - mean_y)
    return center, mean_y, centered.T @ dual


def train(source, output):
    started = time.monotonic()
    data = list(samples(source))
    seeds = np.array([row[0] for row in data])
    y = np.array([row[2] for row in data])
    x = np.array([row[3] for row in data])
    assert len(np.unique(seeds)) == 50
    prediction = np.empty_like(y)
    for fold in range(5):
        test = seeds % 5 == fold
        center, mean_y, weights = fit(x[~test], y[~test])
        prediction[test] = (x[test] - center) @ weights + mean_y
    err_cm = 100 * np.abs(prediction - y)
    center, mean_y, weights = fit(x, y)
    radius = 1.25 * float(np.linalg.norm(x - center, axis=1).max())
    result = {"task": "T7", "camera": "first_person", "source": str(source), "training_seeds": np.unique(seeds).tolist(),
              "n_frames": len(x), "center": center.tolist(), "coefficients": weights.tolist(), "mean_opening_m": float(mean_y),
              "valid_feature_radius": radius, "weighted_regularization": RIDGE, "elapsed_cpu_wall_s": round(time.monotonic()-started, 2),
              "validation": {"seed_disjoint_folds": 5, "mae_cm": round(float(err_cm.mean()), 3),
                "median_abs_error_cm": round(float(np.median(err_cm)), 3), "p90_abs_error_cm": round(float(np.quantile(err_cm,.9)),3),
                "max_abs_error_cm": round(float(err_cm.max()),3),
                "below_12cm_predicted_at_least_14cm": int(np.sum((y < .12) & (prediction >= .14))),
                "above_16cm_predicted_below_14cm": int(np.sum((y >= .16) & (prediction < .14)))}}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["validation"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.source, args.output)
