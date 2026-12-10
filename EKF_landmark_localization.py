"""Independent 2D landmark-based EKF implementation.

Receives numerical arrays from the caller (can be modified for a .pickle file)

The core prediction, manually derived Jacobians, LiDAR measurement model,
and estimate corrections follow the original Klaman Filter formulation.
"""

import numpy as np
from visualize_EKF import plot_estimates


# Function to wraps angle to (-pi, pi] range
def wraptopi(x):
    wrapped = (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi
    wrapped = np.where(wrapped <= -np.pi, wrapped + 2 * np.pi, wrapped)
    return float(wrapped) if wrapped.ndim == 0 else wrapped


def measurement_update(lk, rk, bk, P_check, x_check, d, cov_y):
    # 1. Compute measurement Jacobian
    # The point of measurement Jacobian is to capture how the change of states affect the measurements

    # Defining x, y from the landmark position
    x_l = lk[0]
    y_l = lk[1]

    # The following equations describe the relationship between the pose of the car (states) and the LiDAR measurements
    # Car pose:
    x_k = x_check[0]
    y_k = x_check[1]
    theta_k = x_check[2]

    # Compact formulation (theta here is the car's heading, not the bearing (bk)).
    A = (x_l - x_k - d * np.cos(theta_k))
    B = (y_l - y_k - d * np.sin(theta_k))

    rho_sq = A**2 + B**2
    if rho_sq <= 1e-12:
        raise ValueError("bearing Jacobian is undefined (landmark may coincide with scanner)")

    # Computing the measurement model Jacobian
    # Partial Derivatives are computed externally using software, verified using centered difference formula using h = 1e-4
    dh1_dx_k = -(A / np.sqrt(rho_sq))
    dh1_dy_k = -(B / np.sqrt(rho_sq))
    dh1_dtheta_k = ((d * A * np.sin(theta_k)) - (d * B * np.cos(theta_k))) / np.sqrt(rho_sq)

    dh2_dx_k = B / rho_sq
    dh2_dy_k = -(A / rho_sq)
    dh2_dtheta_k = -((d * A * np.cos(theta_k)) + (d * B * np.sin(theta_k))) / rho_sq - 1

    # Finally, the measurement mean Jacobian H is assembled
    H_k = np.array([[dh1_dx_k, dh1_dy_k, dh1_dtheta_k],
                    [dh2_dx_k, dh2_dy_k, dh2_dtheta_k]])

    # The PD of measurement noise Jacobian is unity matrix
    M_k = np.eye(2)

    # Sanity shape check:
#     print("x_check:", x_check.shape)
#     print("H_k:", H_k.shape)
#     print("P_check:", P_check.shape)
#     print("M_k:", M_k.shape)
#     print("cov_y:", cov_y.shape)


    # 2. Compute Kalman Gain
    K_k = P_check @ H_k.T @ np.linalg.inv(
        (H_k @ P_check @ H_k.T) + (M_k @ cov_y @ M_k.T)
    )

    # 3. Correct predicted state (remember to wrap the angles to (-pi,pi])
    range_check = np.sqrt(rho_sq)
    bearing_check = wraptopi(np.arctan2(B, A) - theta_k)

    # Actual measurements are supplied, so:
    y_k = np.array([rk, bk], dtype=float)

    # Predicted measurements (run the measurement function h on the taken state vector)
    y_k_check = np.array([range_check, bearing_check])

    # Define bearing innovation index (remember, it is in radians) to wrap the angle
    innovation = y_k - y_k_check
    innovation[1] = wraptopi(innovation[1])

    # Then, correct the predicted state (ensure wrapping of the output theta)
    x_k_hat = x_check + K_k @ innovation
    x_k_hat[2] = wraptopi(x_k_hat[2])

    # 4. Correct covariance
    I_mat = np.eye(3)
    P_k_hat = (I_mat - K_k @ H_k) @ P_check

    # Just to stay consistent with the rest of the code (It is more practical to have different names for returns)
    x_check = x_k_hat
    P_check = P_k_hat

    return x_k_hat, P_k_hat


# Assuming time-stamped data of lenght = len(t), motion prediction with a loop incremant of k
# k loops over starting from a non-zero value. 
# Note: remember to enforce datatype

def motion_prediction(x_previous, P_previous, v_k, om_k, T, Q_km):
    # 1. Update state with odometry readings (remember to wrap angles)
    x_check = np.zeros(3)
    theta_prev = x_previous[2]

    x_check[0] = x_previous[0] + T * v_k * np.cos(theta_prev)
    x_check[1] = x_previous[1] + T * v_k * np.sin(theta_prev)
    x_check[2] = wraptopi(x_previous[2] + T * om_k)

    # 2. Motion model Jacobian with respect to previous state
    # The vector [3x1], assuming additive noise zero (to isolate model's sensitivity to state uncertainity)
    # F_km = np.zeros([3, 3])
    # theta_k = float(wraptopi(x_check[2]))
    F_km = np.array([[1, 0, -T * v_k * np.sin(theta_prev)],
                     [0, 1,  T * v_k * np.cos(theta_prev)],
                     [0, 0,  1]], dtype=np.float64)

    # 3. Motion model Jacobian with respect to process noise vector (velocity, angular rate)
    # L_km = np.zeros([3, 2])
    L_km = np.array([[T * np.cos(theta_prev), 0],
                     [T * np.sin(theta_prev), 0],
                     [0, T]], dtype=np.float64)

    # 4. Propagate uncertainty
    P_check = (F_km @ P_previous @ F_km.T) + (L_km @ Q_km @ L_km.T)

    return x_check, P_check

### Main estimation runs here ###

# Data-entry function for user-input parameters and covariance - Runs the previous fucntions
##### (Note: this fucntion is optimized with AI assistance) #####
def run_filter(t, v, om, r, b, l, d, initial_state,
               Q_km = None, cov_y = None, initial_covariance = None):
    """ This will execute the odometry + sequential-landmark EKF on caller's arrays.
    
    t: time in seconds; v, om: velocity and rotational velocity inputs indexed at step k;
    r, b: range (m) and bearing (rad); l: landmark x, y coordinates;
    d: ranger scanner offset from center; initial_state: (3,) pose [x, y, heading].
    """
    t = np.asarray(t, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    om = np.asarray(om, dtype=float).reshape(-1)
    r = np.asarray(r, dtype=float)
    b = np.asarray(b, dtype=float)
    l = np.asarray(l, dtype=float)
    n = len(t)
    if n < 1 or v.shape != (n,) or om.shape != (n,) or l.ndim != 2 or l.shape[1] != 2:
        raise ValueError("Expected time, speed, rate vectors and (M, 2) landmark coordinates")
    if r.shape != (n, len(l)) or b.shape != (n, len(l)):
        raise ValueError("Range and bearing arrays must be (N, M)")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Time stamps must increase strictly")

    Q_km = np.diag([0.01, 0.01]) if Q_km is None else np.asarray(Q_km, dtype=float)
    cov_y = np.diag([0.1, 0.1]) if cov_y is None else np.asarray(cov_y, dtype=float)
    initial_covariance = (np.diag([1, 1, 0.1]) if initial_covariance is None
                          else np.asarray(initial_covariance, dtype=float))
    if Q_km.shape != (2, 2) or cov_y.shape != (2, 2) or initial_covariance.shape != (3, 3):
        raise ValueError("Covariances must have dimensions 2x2, 2x2 and 3x3")

    x_est = np.zeros((n, 3))
    P_est = np.zeros((n, 3, 3))
    x_est[0] = np.asarray(initial_state, dtype=float).reshape(3)
    x_est[0, 2] = wraptopi(x_est[0, 2])
    P_est[0] = initial_covariance

    # Main recursive filter: predict, update sequentially for each landmark, save.
    for k in range(1, n):
        T = t[k] - t[k-1]
        x_check, P_check = motion_prediction(x_est[k-1], P_est[k-1], v[k], om[k], T, Q_km)

        for i in range(len(l)):
            x_check, P_check = measurement_update(
                l[i], r[k, i], b[k, i], P_check, x_check, d, cov_y
            )

        # Set final state predictions for timestep
        x_est[k] = x_check
        P_est[k] = P_check

    return x_est, P_est

# Uncomment to plot using visualize file
# plot_estimates(t, x_est)

''' Optimization Section (Covariance tunning)'''

### Covariance optimization with cost fucntion J ###

# Heading RoC (ripple)
def ripple_cost_f(x_est, error_th=0.01):
    """ Here, measuring the heading's rate of change and evaluating it agaisnt a threshold margin.
          """
    # Preserve the original heading-ripple criterion, without running tuning by default
    J = 0.0
    if len(x_est) < 3:
        return J

    for k in range(2, len(x_est)):
        # Measure heading change from k-2 to k-1 step
        change_previous = wraptopi(x_est[k-1, 2] - x_est[k-2, 2])

        # Measure heading change from k-1 to k
        change_current = wraptopi(x_est[k, 2] - x_est[k-1, 2])

        # Rate of change of heading
        ripple = abs(wraptopi(change_current - change_previous))

        # Penalise ripple above the threshold
        if ripple > error_th:
            error = ripple - error_th
            J = J + error**2

    # Taking the average over the number of available comparisons
    J = J / (len(x_est) - 2)

    return J

# This function is optional. Covariances candidates for r and b are provided in an array for the optimizer to determine
# the values with the lower cost
def select_measurement_variances(t, v, om, r, b, l, d, initial_state,
                                 r_candidates, b_candidates,
                                 Q_km = None, initial_covariance = None, error_th = 0.01):
    """Optional reuse of the existing ripple-based variance search. Not used by the core filter and does not create new conditions.
    """
    best_J = np.inf
    best_r_var = None
    best_b_var = None
    best_x_est = None
    best_P_est = None

    for r_var in r_candidates:
        for b_var in b_candidates:
            cov_y = np.diag([r_var, b_var])
            x_est, P_est = run_filter(t, v, om, r, b, l, d, initial_state,
                                      Q_km=Q_km, cov_y=cov_y,
                                      initial_covariance=initial_covariance)
            J = ripple_cost_f(x_est, error_th)
            if J < best_J:
                best_J = J
                best_r_var = r_var
                best_b_var = b_var
                best_x_est = x_est.copy()
                best_P_est = P_est.copy()

    return best_r_var, best_b_var, best_J, best_x_est, best_P_est
