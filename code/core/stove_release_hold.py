"""Delay the first left-arm withdrawal until the T6 gripper clears the knob."""

from collections import deque


class StoveReleaseHold:
    MIN_CLOSURE_FRAMES = 15
    MAX_HOLD_FRAMES = 20
    CLEAR_OPENING = .85

    def __init__(self):
        self.start_step = None
        self.held_frames = 0
        self.waiting = False
        self.hold_target = None
        self.delayed_targets = deque()

    def update(self, step, target, previous_target, wants_open, closed_steps, opening):
        if self.start_step is None:
            if not wants_open or closed_steps < self.MIN_CLOSURE_FRAMES:
                return target
            self.start_step = step
            self.hold_target = previous_target.copy()
            self.waiting = True

        self.delayed_targets.append(target.copy())
        if self.waiting and wants_open and opening < self.CLEAR_OPENING and self.held_frames < self.MAX_HOLD_FRAMES:
            self.held_frames += 1
            return self.hold_target
        self.waiting = False
        return self.delayed_targets.popleft()
