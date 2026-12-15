"""Flag rapid handle slip before the existing retry's nearly closed jaw threshold."""

from collections import deque

import numpy as np

from drawer_handle_retry import DrawerHandleRetry


MAX_OPENING_M = .13


class SlipCue:
    def __init__(self):
        self.openings = deque(maxlen=6)
        self.first_retained_x = None

    def seen(self, closed_steps, jaw_width, wrist_x):
        self.openings.append(float(jaw_width))
        if not closed_steps:
            self.openings.clear()
            self.first_retained_x = None
            return False
        if (self.first_retained_x is None and 14 <= closed_steps <= 27
                and .20 <= jaw_width <= .85):
            self.first_retained_x = wrist_x
        return (self.first_retained_x is not None and 28 <= closed_steps <= 72
                and len(self.openings) == self.openings.maxlen and .18 <= jaw_width <= .55
                and self.openings[0] - jaw_width >= .22 and self.first_retained_x - wrist_x >= .04)


class VisionAwareHandleRetry(DrawerHandleRetry):
    def target(self, step, closed_steps, opening, measured_arm, early_slip=False):
        if (early_slip and self.retry_step is None and not self.first_grasp_finished
                and self.last_retained is not None and np.linalg.norm(measured_arm - self.last_retained) <= .45):
            self.retry_step = step
            self.reopen_pose = measured_arm.copy()
        return super().target(step, closed_steps, opening, measured_arm)
