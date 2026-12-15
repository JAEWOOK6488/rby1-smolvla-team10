"""Calibrate the microwave angle from oracle training RGB before grading a gated push."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE = Path("/home/jwj/datasets/vla_lab/T5/oracle_raw")
CROP = (350, 90, 630, 370)
SIZE = (20, 20)
RIDGE = .25


def feature(rgb):
    image = Image.fromarray(rgb).crop(CROP).resize(SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image.convert("L"), dtype=np.float32).ravel() / 255


def estimate(rgb, calibration):
    if rgb.shape != (480, 640, 3):
        return None
    row = feature(rgb) - calibration["center"]
    if np.linalg.norm(row) > calibration["valid_radius"]:
        return None
    return float(np.clip(row @ calibration["weights"] + calibration["intercept_rad"], 0., np.pi / 2))


def samples():
    for p in sorted(SOURCE.glob("episode-*")):
        layout = json.loads((p / "initial_state.json").read_text())["layout"]
        meta = json.loads((p / "episode.json").read_text())
        seed = layout["seed"]
        if not 0 <= seed <= 9999 or not meta["success_original"] or meta["task"] != "T5":
            raise ValueError(f"Unexpected training episode: {p}")
        buckets = {}
        with (p / "success_state.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                step = r["step"]
                if not 240 <= step < meta["frames"]:
                    continue
                if step % 2:
                    continue
                state = r["articulations"]["microwave_axis_group_1"]["data"]
                pos = float(state["joint_pos"][0][state["joint_names"].index("microjoint")])
                buckets.setdefault(round(np.degrees(pos) / 5), []).append((step, pos))
        for values in buckets.values():
            for step, pos in {values[len(values)//4], values[len(values)*3//4]}:
                with Image.open(p / f"first_person/{step:06d}.png") as image:
                    yield seed, feature(np.asarray(image.convert("RGB"))), pos


def fit(x, y):
    center, intercept = x.mean(axis=0), float(y.mean())
    norm = x - center
    weight = np.linalg.solve(norm.T @ norm + RIDGE * np.eye(norm.shape[1]), norm.T @ (y - intercept))
    return center, weight, intercept


def calibrate():
    rows = list(samples())
    seeds = np.array([r[0] for r in rows])
    x = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    assert len(set(seeds)) == 50
    prediction = np.empty(len(y))
    for fold in range(5):
        test = seeds % 5 == fold
        center, weight, intercept = fit(x[~test], y[~test])
        prediction[test] = (x[test] - center) @ weight + intercept
    delta = np.degrees(abs(prediction - y))
    band = (y >= np.deg2rad(40)) & (y <= np.deg2rad(68))
    center, weight, intercept = fit(x, y)
    summary = {
        "frames": len(rows), "overall_p90_deg": round(float(np.quantile(delta, .90)), 3),
        "near_threshold_frames": int(band.sum()), "near_threshold_p90_deg": round(float(np.quantile(delta[band], .90)), 3),
        "wide_predicted_below_54": int(((y >= np.deg2rad(60)) & (prediction < np.deg2rad(54))).sum()),
        "shallow_predicted_above_54": int(((y < np.deg2rad(49)) & (prediction > np.deg2rad(54))).sum()),
    }
    data = {"task": "T5", "training_seeds": sorted(set(seeds.tolist())), "crop": CROP, "size": SIZE,
            "center": center.tolist(), "weights": weight.tolist(), "intercept_rad": intercept,
            "valid_radius": 1.2 * float(np.linalg.norm(x - center, axis=1).max()),
            "validation": summary}
    Path(__file__).with_name("calibration.json").write_text(json.dumps(data, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    calibrate()
