"""Detect the final T5 door push using only proprioception and gripper commands."""
from collections import deque

import numpy as np


class MicrowavePush:
    def __init__(self, extension_m):
        self.extension_m = extension_m
        self.closed_frames = 0
        self.released_handle = False
        self.push_motion = deque(maxlen=11)
        self.direction = None
        self.start_step = None

    def update(self, step, tcp, jaw_open):
        if jaw_open:
            self.released_handle |= self.closed_frames >= 15
            self.closed_frames = 0
            self.push_motion.clear()
            return None

        self.closed_frames += 1
        if not self.released_handle:
            return None

        if self.start_step is None:
            self.push_motion.append(np.asarray(tcp, dtype=float))
            if len(self.push_motion) < self.push_motion.maxlen:
                return None
            x, y, z = tcp
            travel = self.push_motion[-1] - self.push_motion[0]
            planar = np.linalg.norm(travel[:2])
            # After putting the closed fingers behind the door, they track the arc
            # toward positive y at approximately constant height.
            if not (x < .63 and -.31 < y < -.18 and .89 < z < .99
                    and travel[1] > .027 and abs(travel[2]) < .018):
                return None
            self.direction = np.r_[travel[:2] / planar, 0.]
            self.start_step = step

        elapsed = step - self.start_step
        scale = min(1., (elapsed + 1) / 12, (42 - elapsed) / 16)
        if scale <= 0.:
            return None
        return self.direction * (self.extension_m * scale)
