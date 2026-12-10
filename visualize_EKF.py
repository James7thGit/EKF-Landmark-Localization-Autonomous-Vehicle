
import numpy as np
import matplotlib.pyplot as plt


"""
    Visualizing the EKF estimated trajectory ad heading.
    t: timestamps [s], x_est: estimated states [x, y, theta]
    """

def plot_estimates(t, x_est):

    # 1. Plot estimated 2D trajectory
    fig, ax = plt.subplots()
    ax.plot(x_est[:, 0], x_est[:, 1])
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('EKF Filtered Trajectory')
    ax.grid(True)
    ax.axis('equal')

    # 2. Plot estimated heading
    fig, ax = plt.subplots()
    ax.plot(t, x_est[:, 2])
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Heading [rad]')
    ax.set_title('EKF Filtered Heading')
    ax.grid(True)

    plt.show()
