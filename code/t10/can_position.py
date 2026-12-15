"""Fit T10 can centers from the top lids in the existing front RGB camera."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, find_objects, label


REGIONS = {"alphabet_soup": (265, 348, 101, 215), "tomato_sauce": (265, 350, 440, 535)}


def lid_feature(image, name):
    if image.shape != (480, 640, 3):
        return None
    y0, y1, x0, x1 = REGIONS[name]
    crop = image[y0:y1, x0:x1].astype(np.int16)
    high, low = crop.max(axis=2), crop.min(axis=2)
    components, _ = label(binary_opening((high - low < 32) & (low > 53) & (high < 235)))
    scores = []
    for tag, region in enumerate(find_objects(components), 1):
        ys, xs = region
        if ys.start == 0 or xs.start == 0 or ys.stop == y1-y0 or xs.stop == x1-x0:
            continue
        height, width = ys.stop - ys.start, xs.stop - xs.start
        if not 21 <= height <= 42 or not 21 <= width <= 42:
            continue
        rows, cols = np.where(components[region] == tag)
        if 390 <= len(rows) <= 1100 and len(rows) / (height * width) >= .50:
            scores.append((len(rows), [1., (x0 + xs.start + cols.mean()) / 640,
                                       (y0 + ys.start + rows.mean()) / 480]))
    if not scores:
        return None
    return np.array(max(scores, key=lambda row: row[0])[1])


def fit(demos, name, feature_fn=lid_feature):
    features, coordinates, valid = [], [], []
    for seed, image, objects in demos:
        feature = feature_fn(image, name)
        if feature is not None:
            features.append(feature)
            coordinates.append([objects[name][axis] for axis in ("x", "y")])
            valid.append(seed)
    x, y = np.array(features), np.array(coordinates)
    assert len(valid) >= 45, (name, len(valid))
    errors = []
    for index, target in enumerate(y):
        other = np.arange(len(y)) != index
        coefficients = np.linalg.lstsq(x[other], y[other], rcond=None)[0]
        errors.append(float(np.linalg.norm(x[index] @ coefficients - target) * 100))
    return {"training_seeds": valid,
            "excluded_training_seeds": sorted({seed for seed, _, _ in demos} - set(valid)),
            "xy_bounds_m": [y.min(axis=0).tolist(), y.max(axis=0).tolist()],
            "coefficients": np.linalg.lstsq(x, y, rcond=None)[0].tolist(),
            "leave_one_seed_out_cm": dict(zip(("median", "p90", "max"),
                                              np.quantile(errors, [.5, .9, 1.]).round(3).tolist()))}


def predict(image, name, profile):
    """Return the can's estimated reset position or None for an unusable image."""
    feature = lid_feature(image, name)
    if feature is None:
        return None
    xy = feature @ np.asarray(profile["coefficients"])
    lower, upper = np.asarray(profile["xy_bounds_m"])
    if np.any(xy < lower - .025) or np.any(xy > upper + .025):
        return None
    return xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    demos = []
    for episode in sorted(args.source.glob("episode-*")):
        layout = json.loads((episode / "initial_state.json").read_text())["layout"]
        metadata = json.loads((episode / "episode.json").read_text())
        assert metadata["success_original"] and 0 <= layout["seed"] <= 9999
        with Image.open(episode / "first_person/000000.png") as frame:
            demos.append((layout["seed"], np.array(frame.convert("RGB")), layout["objects_robot_frame"]))
    assert len(demos) == len({seed for seed, _, _ in demos}) == 50
    result = {"source": str(args.source), "task": "T10",
              "objects": {name: fit(demos, name) for name in REGIONS}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, data in result["objects"].items():
        print(name, len(data["training_seeds"]), data["leave_one_seed_out_cm"])


if __name__ == "__main__":
    main()
