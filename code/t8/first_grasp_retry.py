"""Allow one fresh T3 approach after a settled abnormal first closure."""


def width_outlier(opening):
    if opening <= .13:
        return "empty"
    if opening >= .75:
        return "wide"
    return None


class FirstGraspRetry:
    def __init__(self):
        self.signal = None
        self.signal_frames = 0
        self.trigger_step = None
        self.first_wrist_height = None
        self.finished_first_close = False
        self.finish_step = None
        self.finish_reason = None

    def observe(self, step, closed_steps, opening, wrist_z):
        if self.finished_first_close:
            return
        if closed_steps >= 30:
            self.finished_first_close = True
            return
        if closed_steps < 14:
            self.signal = None
            self.signal_frames = 0
            return
        signal = width_outlier(opening)
        self.signal_frames = self.signal_frames + 1 if signal and signal == self.signal else int(signal is not None)
        self.signal = signal
        if self.signal_frames >= 4:
            self.finished_first_close = True
            self.trigger_step = step
            self.first_wrist_height = wrist_z

    def retreat(self, step, opening, wrist_z):
        """Return a vertical per-frame target offset, or None to use policy control."""
        if self.trigger_step is None or self.finish_step is not None:
            return None
        elapsed = step - self.trigger_step
        height_gain = wrist_z - self.first_wrist_height
        if elapsed >= 28 or (elapsed >= 10 and opening >= .85 and height_gain >= .025):
            self.finish_step = step
            self.finish_reason = "height_reached" if opening >= .85 and height_gain >= .025 else "timeout"
            return None
        if elapsed < 8 or opening < .65:
            return 0.
        return min(.012, max(0., .035 - height_gain))
