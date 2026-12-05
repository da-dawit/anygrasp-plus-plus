"""Wrist wrench from the arm's joint torques, no force sensor.

At rest the motors hold the arm's own weight and the load: tau = g(q) + J^T [F, M], with F, M what the hand does to the
object at the TCP. g(q) comes from a model of the arm whose link masses are a bit off, so the same difference is
measured just before the fingers close, when there is no load, and subtracted (tare).
"""
import mujoco
import numpy as np

MASS_ERR = 0.05          # relative error of the link masses in the arm model


def arm_model(m, seed, err=MASS_ERR):
    """Copy of the model with wrong link masses: what the controller believes the arm weighs."""
    import copy
    mb = copy.deepcopy(m)
    rng = np.random.default_rng(seed)
    for b in range(m.nbody):
        if m.body(b).name.startswith(("link", "hand", "left_f", "right_f")):
            s = 1 + err * rng.standard_normal()
            mb.body_mass[b] *= s
            mb.body_inertia[b] *= s
    return mb


def gravity(mb, d, arm, q):
    """Torques that hold the arm still at q."""
    d.qpos[arm.qadr] = q
    d.qvel[:] = 0
    mujoco.mj_kinematics(mb, d)
    mujoco.mj_comPos(mb, d)
    Jp, g = np.zeros((3, mb.nv)), np.zeros(mb.nv)
    for b in arm.robot_bodies:
        mujoco.mj_jacBodyCom(mb, d, Jp, None, b)
        g += 9.81 * mb.body_mass[b] * Jp[2]
    return g[arm.dadr]


def wrench(mb, d, arm, q, tau, q0, tau0):
    """F, M of the hand on the object about the TCP, TCP position. q0, tau0: the tare reading."""
    r = (tau - gravity(mb, d, arm, q)) - (tau0 - gravity(mb, d, arm, q0))
    d.qpos[arm.qadr] = q
    mujoco.mj_kinematics(mb, d)
    mujoco.mj_comPos(mb, d)
    Jp, Jr = np.zeros((3, mb.nv)), np.zeros((3, mb.nv))
    mujoco.mj_jacSite(mb, d, Jp, Jr, arm.tcp)
    J = np.vstack([Jp[:, arm.dadr], Jr[:, arm.dadr]])
    w = np.linalg.lstsq(J.T, r, rcond=None)[0]
    return w[:3], w[3:], d.site_xpos[arm.tcp].copy(), J
