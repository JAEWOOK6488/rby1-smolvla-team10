"""One tactile-proxy recovery attempt for T7's first drawer grasp."""

import numpy as np


class DrawerHandleRetry:
    """Reopen and return to the last wrist pose where the jaws were spread by the handle."""

    def __init__(self):
        self.started_closing = False
        self.first_grasp_finished = False
        self.last_retained = None
        self.retry_step = None
        self.reopen_pose = None

    def target(self, step, closed_steps, opening, measured_arm):
        if self.retry_step is not None:
            elapsed = step-self.retry_step
            if elapsed < 15:
                return self.reopen_pose, True
            if elapsed < 29:
                fraction = (elapsed-14)/14
                ease = fraction*fraction*(3-2*fraction)
                return (1-ease)*self.reopen_pose + ease*self.last_retained, True
            if elapsed < 48:
                return self.last_retained, False
            return None

        if self.first_grasp_finished:
            return None
        if not closed_steps:
            self.first_grasp_finished = self.started_closing
            return None
        self.started_closing = True
        if 14 <= closed_steps <= 64 and .20 <= opening <= .85:
            self.last_retained = measured_arm.copy()
        if (18 <= closed_steps <= 64 and opening < .13 and self.last_retained is not None
                and np.linalg.norm(measured_arm-self.last_retained) <= .45):
            self.retry_step = step
            self.reopen_pose = measured_arm.copy()
            return self.reopen_pose, True
        return None
