"""Enable a small extra push only when the T5 door stalls in the final sweep."""

import math


class AngleGate:
    def __init__(self):
        self.enabled = None
        self.gain = 0.
        self.last_angle = None
        self.decision_deg = None

    def update(self, elapsed, angle):
        if angle is not None:
            self.last_angle = angle
        if elapsed >= 12 and self.enabled is None and self.last_angle is not None:
            self.decision_deg = math.degrees(self.last_angle)
            self.enabled = self.decision_deg < 45.
        if self.last_angle is not None and self.last_angle >= math.radians(54.):
            self.enabled = False
        self.gain = min(1., self.gain + .2) if self.enabled else max(0., self.gain - .2)
        return self.gain
