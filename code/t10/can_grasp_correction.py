"""Bound the left wrist's XY adjustment at the first sustained soup-can grasp."""

from itertools import islice

import numpy as np
import pinocchio as pin

from kinematics import build_rby, solve_arm
from rby1_format import NAMES


class CanGraspCorrection:
    def __init__(self, position_xy, limit, model=None):
        self.position = position_xy
        self.limit = limit
        self.model = model or build_rby()
        self.left_q = [self.model.model.joints[self.model.model.getJointId(name)].idx_q
                       for name in NAMES[7:14]]
        self.offset = np.zeros(2)
        self.close_step = None
        self.close_offset = np.zeros(2)
        self.maximum_achieved = 0.
        self.first_application = None

    def pose(self, action):
        q = self.model.q_from_dict(dict(zip(NAMES[:14], action[:14])))
        self.model.fk(q)
        return q, self.model.pose("left")

    def update(self, step, action, forecast):
        if self.position is None or self.limit == 0:
            return
        target_offset = np.zeros(2)
        if self.close_step is None:
            preview = tuple(islice(forecast, 24 + 8))
            for ahead in range(min(25, len(preview) - 7)):
                if not all(item[15] <= .5 for item in preview[ahead:ahead + 8]):
                    continue
                _, pose = self.pose(preview[ahead])
                delta = self.position - pose.translation[:2]
                gap = float(np.linalg.norm(delta))
                if gap > .12:
                    break
                target_offset = delta * (min(self.limit, gap) / max(gap, 1e-8))
                target_offset *= min(1., (25 - ahead) / 12.)
                if ahead == 0:
                    self.close_step = step
                    self.close_offset = target_offset.copy()
                break
        else:
            target_offset = self.close_offset * np.clip((31 - step + self.close_step) / 16, 0., 1.)
        change = target_offset - self.offset
        self.offset += change * min(1., .003 / max(float(np.linalg.norm(change)), 1e-8))
        if np.linalg.norm(self.offset) < .0005:
            return
        q, pose = self.pose(action)
        goal = pin.SE3(pose.rotation, pose.translation + np.r_[self.offset, 0.])
        result, error, angle_error = solve_arm(self.model, "left", goal, q, max_iters=5)
        if error > .003 or angle_error > .04:
            return
        action[7:14] = result[self.left_q]
        actual = np.linalg.norm(self.model.pose("left").translation[:2] - pose.translation[:2])
        self.maximum_achieved = max(float(actual), self.maximum_achieved)
        if self.first_application is None:
            self.first_application = step
