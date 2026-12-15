"""Detect loss of the middle bowl on its first T8 lift."""

from first_grasp_retry import FirstGraspRetry


class BowlSlipRetry(FirstGraspRetry):
    def __init__(self):
        super().__init__()
        self.close_height = None
        self.closed_long_enough = False
        self.contact_frames = 0
        self.had_contact = False
        self.empty_frames = 0

    def observe(self, step, closed_steps, opening, wrist_z):
        if self.finished_first_close:
            return
        if closed_steps == 0:
            self.finished_first_close = self.closed_long_enough
            self.close_height = wrist_z
            self.contact_frames = 0
            self.had_contact = False
            self.empty_frames = 0
            return
        if closed_steps >= 12:
            self.closed_long_enough = True
        if closed_steps < 10 or self.close_height is None:
            return
        if .12 <= opening <= .45:
            self.contact_frames += 1
            self.had_contact |= self.contact_frames >= 4
        else:
            self.contact_frames = 0
        if closed_steps < 14:
            return
        self.empty_frames = self.empty_frames + 1 if self.had_contact and opening <= .055 else 0
        if self.empty_frames >= 4 and wrist_z - self.close_height > .015:
            self.finished_first_close = True
            self.trigger_step = step
            self.first_wrist_height = wrist_z
            self.signal = "bowl_slip"
