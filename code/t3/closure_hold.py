"""Limit motion away from the RGB grasp target during first closure."""
import numpy as np


class ClosureHold:
    def __init__(self):
        self.start = None
        self.radius_m = None
        self.finished = False
        self.steps_changed = 0
        self.max_achieved = 0.

    def offset(self, step, closed, current_xy, planned_xy, estimate_xy, closure):
        if self.finished:
            return None
        if self.start is None:
            if step != closure:
                return None
            if max(np.linalg.norm(current_xy - estimate_xy),
                   np.linalg.norm(planned_xy - estimate_xy)) > .022:
                self.finished = True
                return None
            self.radius_m = max(.006, np.linalg.norm(planned_xy - estimate_xy) + .004)
            self.start = step

        elapsed = step - self.start
        if not closed or elapsed >= 20:
            self.finished = True
            return None
        radial = estimate_xy - planned_xy
        distance = np.linalg.norm(radial)
        excess = distance - self.radius_m
        if excess <= 0.:
            return None
        weight = min(1., (20 - elapsed) / 8)
        return radial * (weight * min(.035, excess) / distance)

    def record(self, achieved):
        self.steps_changed += int(achieved > .0005)
        self.max_achieved = max(self.max_achieved, achieved)
