
import numpy as np

from EKF_landmark_localization import run_filter
from visualize_EKF import plot_estimates

# 1. Load independent measurement data
data = np.load("data/labeled_measurment_file.type")

t = data["t"]                   # Timestamps
v = data["v"]                   # Translational velocity
om = data["om"]                 # Angular velocity
r = data["r"]                   # LiDAR ranges
b = data["b"]                   # LiDAR bearings
l = data["l"]                   # Landmark coordinates
d = float(data["d"])            # LiDAR sensor offset
initial_state = data["initial_state"]

# 2. Run EKF
x_est, P_est = run_filter(
    t, v, om, r, b, l, d, initial_state
)

# 3. Plot estimated trajectory and heading
plot_estimates(t, x_est)
