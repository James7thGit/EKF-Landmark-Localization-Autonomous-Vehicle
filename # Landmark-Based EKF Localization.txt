# Landmark-Based EKF Localization

A Python implementation of a 2D Extended Kalman Filter (EKF) for estimating a mobile robot's position and heading from velocity inputs and LiDAR range/bearing observations of known landmarks.

The implementation contains motion and measurement Jacobians, including the LiDAR's offset from the robot centre. It uses sequential landmark updates and tracks the state covariance throughout the estimation process using the standard EKF formulation.

## Implementation

- **State:** position and heading, `x = [x, y, theta]`.
- **Prediction:** translational and angular-velocity inputs, with motion Jacobians `F_km` and `L_km`.
- **Correction:** landmark range and bearing measurements, analytical measurement Jacobian `H_k`, and wrapped angular innovations.
- **Uncertainty:** process and measurement covariance propagation.
- **Optional tuning:** a heading-ripple cost function and a search over candidate range/bearing variances.

## Requirements

- Python 3
- NumPy
- Matplotlib
- Pickle library, if used

## Usage

Download or clone this repository. The estimator is provided in `EKF_landmark_localization.py`, and it expects **your own numerical data**; no dataset is included.

```python
from EKF_landmark_localization import run_filter

# Provide t, v, om, r, b, l, d and initial_state from your data.
x_est, P_est = run_filter(t, v, om, r, b, l, d, initial_state)
```

Inputs: `t` = time (seconds), `v` : velocity (m/s), `om` : rotational velocity (rad/sec); `r` and `b` : bearing (rad) and range (m); `l` : landmark position x, y (m); `d` is the LiDAR offset from the center (m); `state vector` : [x, y, theta]. Optional covariance matrices can be supplied as `Q_km`, `cov_y` and `initial_covariance`.

By saving the accompanying `visualize_EKF.py` script, the outputs (the estimated 2D trajectory and heading over time) can be plotted with:

```python
from visualize import plot_estimates
plot_estimates(t, x_est)
```

## Background

This personal implementation was developed while studying state estimation and localization in the University of Toronto's *Self-Driving Cars* specialization. It is intended to demonstrate the mathematical formulation and software implementation of an EKF using independently supplied data. No Coursera assessment datasets or files are distributed here.
