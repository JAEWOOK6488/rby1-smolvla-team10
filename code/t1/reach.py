"""Correct a short first bowl approach along the robot's forward axis."""

import numpy as np


class FirstCloseReach:
    def __init__(self, target_xy, wrist_z_limits=(.795, .84)):
        self.target_xy = target_xy
        self.wrist_z_limits = wrist_z_limits
        self.started = None
        self.finished = False
        self.offset_m = 0.

    def start(self, step, wrist):
        if self.target_xy is None:
            self.finished = True
            return
        dx, dy = self.target_xy - np.asarray(wrist[:2])
        if .015 < dx < .07 and abs(dy) < .03 and self.wrist_z_limits[0] <= wrist[2] <= self.wrist_z_limits[1]:
            self.started = step
        else:
            self.finished = True

    def update(self, step, target_x, jaw_closed):
        if self.started is None or self.finished:
            return 0.
        elapsed = step - self.started
        needed = np.clip(self.target_xy[0] - .008 - target_x, 0., .020)
        desired = needed if elapsed < 12 and jaw_closed else 0.
        self.offset_m += float(np.clip(desired - self.offset_m, -.003, .003))
        if not desired and self.offset_m <= .0005 and (elapsed >= 12 or not jaw_closed):
            self.finished = True
        return float(min(self.offset_m, needed))
