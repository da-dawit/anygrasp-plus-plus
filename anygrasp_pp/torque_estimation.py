"""Static horizontal CoM estimation from a compensated joint-torque residual.

This numerical component is not connected to M3. Its caller must supply a world-frame wrist Jacobian and
joint-torque residual after taring, arm dynamics/gravity compensation and sensor processing. No simulator
contact forces or true object CoM are inputs. Static gravity alone does not observe vertical CoM.
"""
import numpy as np


def estimate_static(jacobian, torque_residual, tcp_world, torque_covariance, *, min_upward_force=0.1,
                    max_condition=1e6):
    """Estimate load mass and horizontal CoM from tau ~= J.T @ [F, M].

    Jacobian rows are world-frame linear then angular velocity, and its columns correspond to the supplied
    torque residual. The wrench is the hand's upward support wrench about tcp_world. Covariance represents the
    *complete residual*, including any tare noise/correlation that the caller models. Raises ValueError when the
    wrench is unobservable or the vertical load is too small. The condition threshold depends on the Jacobian's
    chosen units/scaling. Returns SI units and a local linearized CoM covariance, not a calibrated confidence interval.
    """
    J = np.asarray(jacobian, dtype=float)
    tau = np.asarray(torque_residual, dtype=float)
    tcp = np.asarray(tcp_world, dtype=float)
    cov = np.asarray(torque_covariance, dtype=float)
    if (not np.isfinite(min_upward_force) or min_upward_force <= 0 or not np.isfinite(max_condition)
            or max_condition < 1):
        raise ValueError('min_upward_force must be positive and max_condition must be at least 1')
    if (J.ndim != 2 or J.shape[0] != 6 or tau.shape != (J.shape[1],) or tcp.shape != (3,)
            or cov.shape != (J.shape[1], J.shape[1])):
        raise ValueError('expected J=(6,n), torque=(n,), tcp=(3,), covariance=(n,n)')
    if not all(np.isfinite(x).all() for x in (J, tau, tcp, cov)):
        raise ValueError('inputs must be finite')
    if not np.allclose(cov, cov.T, atol=1e-10) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError('torque covariance must be symmetric and positive semidefinite')
    singular_values = np.linalg.svd(J.T, compute_uv=False)
    if len(singular_values) < 6 or singular_values[-1] <= 0:
        raise ValueError('wrench is unobservable at this pose')
    condition = float(singular_values[0] / singular_values[-1])
    if condition > max_condition:
        raise ValueError('wrench is too ill-conditioned at this pose')
    inverse = np.linalg.pinv(J.T)
    wrench = inverse @ tau
    fz, tx, ty = wrench[2], wrench[3], wrench[4]
    if fz < min_upward_force:
        raise ValueError('vertical support force is too small for a reliable CoM estimate')
    horizontal = tcp[:2] + np.array([-ty / fz, tx / fz])
    derivative = np.zeros((2, 6))
    derivative[0, 2], derivative[0, 4] = ty / fz**2, -1 / fz
    derivative[1, 2], derivative[1, 3] = -tx / fz**2, 1 / fz
    wrench_cov = inverse @ cov @ inverse.T
    return {'mass_kg': float(fz / 9.81), 'com_xy_m': horizontal,
            'com_xy_cov_m2': derivative @ wrench_cov @ derivative.T,
            'wrench_world': wrench, 'condition': condition}
