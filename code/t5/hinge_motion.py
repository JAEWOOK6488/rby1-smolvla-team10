"""Redirect the proposed push along the opening direction of the T5 door."""

import numpy as np


def tangent_displacement(origin, hinge_xy, displacement):
    radial = origin[:2] - hinge_xy
    radius = np.linalg.norm(radial)
    if radius < .1:
        return None
    tangent = np.array([-radial[1], radial[0]]) / radius
    if tangent @ displacement[:2] < 0:
        tangent = -tangent
    return np.r_[tangent * np.linalg.norm(displacement), 0.]
