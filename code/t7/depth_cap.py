"""Cap excess bowl-approach depth using the camera estimate of the near rim."""
import numpy as np


class BowlDepthCap:
    def __init__(self, *, allowed_depth_m=.012, travel_limit_m=.05):
        self.allowed_depth = allowed_depth_m
        self.travel_limit = travel_limit_m
        self.applied = 0.
        self.first_step = None
        self.max_offset = 0.

    def in_approach_region(self, step, nominal_xyz, bowl, aligned_y):
        x, _, z = nominal_xyz
        close = bowl.closure_step
        if close is not None and step - close >= 66:
            return False
        return (bowl.bowl_phase and abs(aligned_y - bowl.target_xy[1]) <= .05
                and .70 <= z <= .87 and x >= bowl.target_xy[0])

    def update(self, step, act_open, nominal_xyz, bowl, aligned_offset, drawer_ready):
        x, y, _ = nominal_xyz
        offset = 0.
        if drawer_ready and self.in_approach_region(step, nominal_xyz, bowl, y + aligned_offset[1]):
            limit = bowl.target_xy[0] + self.allowed_depth
            excess = x + aligned_offset[0] - limit
            close = bowl.closure_step
            elapsed = 0 if close is None else step - close
            weight = min(1., (66 - elapsed) / 16)
            if close is None or not act_open:
                offset = -min(self.travel_limit, max(0., excess)) * weight
        self.applied += float(np.clip(offset - self.applied, -.004, .004))
        if self.applied < -.0005 and self.first_step is None:
            self.first_step = step
        self.max_offset = max(self.max_offset, -self.applied)
        return self.applied
