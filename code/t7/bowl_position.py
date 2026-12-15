"""Adjust T7's approach to the first sustained bowl closure, after the drawer phase."""
from itertools import chain, islice

import numpy as np


class BowlPositionCorrection:
    def __init__(self, target_xy, limit, lookahead=36, stable_frames=8):
        self.target_xy = target_xy
        self.limit = limit
        self.lookahead = lookahead
        self.stable_frames = stable_frames
        self.drawer_grasp = False
        self.bowl_phase = False
        self.open_steps = 0
        self.closed_steps = 0
        self.pending_step = None
        self.pending_offset = None
        self.closure_step = None
        self.closure_offset = None
        self.applied = np.zeros(2)

    def intended_offset(self, action, tcp_xy):
        offset = self.target_xy - tcp_xy(action)
        distance = np.linalg.norm(offset)
        if .001 < distance <= .10:
            return offset * (min(self.limit, distance) / distance)
        return np.zeros(2)

    def next_closure(self, action, queue):
        commands = tuple(islice(chain((action,), queue), self.lookahead + self.stable_frames))
        closed = [command[15] <= .5 for command in commands]
        candidates = min(self.lookahead + 1, len(commands) - self.stable_frames + 1)
        for distance in range(candidates):
            if all(closed[distance:distance+self.stable_frames]):
                return distance, commands[distance]
        return None

    def update(self, step, action, queue, tcp_xy):
        closed = action[15] <= .5
        self.closed_steps = self.closed_steps + 1 if closed else 0
        self.open_steps = 0 if closed else self.open_steps + 1
        if not self.bowl_phase:
            if self.closed_steps >= 12:
                self.drawer_grasp = True
            self.bowl_phase = self.drawer_grasp and self.open_steps >= 35
            if not self.bowl_phase:
                return self.applied
        desired = np.zeros(2)
        if self.closure_step is None:
            future = self.next_closure(action, queue)
            if future is not None:
                distance, candidate = future
                desired = self.intended_offset(candidate, tcp_xy) * min(1, (self.lookahead + 1 - distance) / 12)
            if not closed:
                self.pending_step = None
                self.pending_offset = None
            elif self.pending_step is None:
                self.pending_step = step
                self.pending_offset = self.intended_offset(action, tcp_xy)
            if closed and self.closed_steps >= self.stable_frames:
                self.closure_step = self.pending_step
                self.closure_offset = self.pending_offset
        if self.closure_step is not None:
            desired = self.closure_offset * np.clip((30 - (step - self.closure_step)) / 18, 0, 1)
        delta = desired - self.applied
        rate = self.limit / 12
        self.applied += delta * min(1, rate / max(np.linalg.norm(delta), 1e-9))
        return self.applied
