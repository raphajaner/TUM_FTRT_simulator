import numpy as np
from numba import njit


@njit(cache=True)
def vehicle_dynamics_st_update_k(x, u, l_r, wheelbase, dt):
    """
    Single-track kinematic vehicle update.

    Parameters
    ----------
    x : ndarray, shape (7,)
        State vector [x_pos, y_pos, steering_angle, speed, yaw_angle, yaw_rate, slip_angle]
    u : ndarray, shape (2,)
        Control input [steer_rate, accel]
    p : dict
        Vehicle parameters, must include 'wheelbase', 'l_r'
    dt : float
        Time step (s)

    Returns
    -------
    x_next : ndarray, shape (7,)
        Updated state vector using pure kinematic model
    """
    # Unpack state and inputs
    x_pos, y_pos, steering_angle, speed, yaw_angle, yaw_rate, slip_angle = x
    steer_rate, accel = u

    # State derivatives
    x_dot = speed * np.cos(yaw_angle + slip_angle)
    y_dot = speed * np.sin(yaw_angle + slip_angle)
    speed_dot = accel
    steering_dot = steer_rate
    yaw_dot = speed * np.tan(steering_angle) * np.cos(slip_angle) / wheelbase
    slip_dot = (1.0 / (1.0 + ((l_r / wheelbase) * np.tan(steering_angle)) ** 2)) * \
               (l_r / (wheelbase * np.cos(steering_angle) ** 2)) * steer_rate
    yaw_rate_dot = (accel * np.tan(steering_angle) * np.cos(slip_angle) / wheelbase + \
                    speed * steer_rate * np.cos(slip_angle) / (wheelbase * np.cos(steering_angle) ** 2) - \
                    speed * np.sin(slip_angle) * np.tan(steering_angle) * slip_dot / wheelbase)

    # Integrate
    x_next = np.array([
        x_pos + x_dot * dt,
        y_pos + y_dot * dt,
        steering_angle + steering_dot * dt,
        speed + speed_dot * dt,
        yaw_angle + yaw_dot * dt,
        yaw_rate + yaw_rate_dot * dt,
        slip_angle + slip_dot * dt
    ])

    return x_next


@njit(cache=True)
def vehicle_dynamics_st_update_pacejka(x, u, p_tires, mu, l_f, l_r, h_cg, mass, I_z, wheelbase, dt):
    """
    Single-track dynamics update mixing Pacejka tire model and kinematic model.

    Parameters
    ----------
    x : ndarray, shape (7,)
        State vector [x_pos, y_pos, steering_angle, speed, yaw_angle, yaw_rate, slip_angle]
    u : ndarray, shape (2,)
        Control input [steer_rate, accel]
    p_tires: np.ndarray, shape (2,
    dt : float
        Time step (s)

    Returns
    -------
    x_next : ndarray, shape (7,)
        Updated state vector (mixed Pacejka + kinematic model)
    vel_components : ndarray, shape (2,)
        Instantaneous body-frame accelerations [vx_dot, vy_dot]
    """
    # Unpack state and inputs
    x_pos, y_pos, steering_angle, speed, yaw_angle, yaw_rate, slip_angle = x
    steer_rate, accel = u

    # Unpack parameters p_tires into params

    B_f = p_tires[0, 0]
    C_f = p_tires[0, 1]
    D_f = p_tires[0, 2]
    E_f = p_tires[0, 3]

    B_r = p_tires[1, 0]
    C_r = p_tires[1, 1]
    D_r = p_tires[1, 2]
    E_r = p_tires[1, 3]

    # Speed thresholds and gravity
    v_b = 2.5
    v_s = 1.0
    v_min = v_b - 2.0 * v_s
    g = 9.81

    # Body-frame velocities
    vx = speed * np.cos(slip_angle)
    vy = speed * np.sin(slip_angle)

    # Slip angles
    if speed >= v_min:
        alpha_f = np.arctan2(-vy - l_f * yaw_rate, vx) + steering_angle
        alpha_r = np.arctan2(-vy + l_r * yaw_rate, vx)
    else:
        alpha_f = 0.0
        alpha_r = 0.0

    # Vertical loads
    F_zf = mass * (-accel * h_cg + g * l_r / l_f + l_r)
    F_zr = mass * (accel * h_cg + g * l_f) / (l_f + l_r)

    # Pacejka lateral forces
    F_yf = mu * D_f * F_zf * np.sin(C_f * np.arctan(B_f * alpha_f - E_f * (B_f * alpha_f - np.arctan(B_f * alpha_f))))
    F_yr = mu * D_r * F_zr * np.sin(C_r * np.arctan(B_r * alpha_r - E_r * (B_r * alpha_r - np.arctan(B_r * alpha_r))))

    # Longitudinal forces split
    F_m = accel * mass

    rear_split = 0.55
    F_xr = rear_split * F_m
    F_xf = (1.0 - rear_split) * F_m

    # Derivatives
    x_dot = vx * np.cos(yaw_angle) - vy * np.sin(yaw_angle)
    y_dot = vx * np.sin(yaw_angle) + vy * np.cos(yaw_angle)
    vx_dot = (F_xr + F_xf * np.cos(steering_angle) - F_yf * np.sin(steering_angle) + vy * yaw_rate * mass) / mass
    vy_dot = (F_yr + F_xf * np.sin(steering_angle) + F_yf * np.cos(steering_angle) - vx * yaw_rate * mass) / mass
    steering_dot = steer_rate
    yaw_dot = yaw_rate
    yaw_rate_dot = (F_yf * l_f * np.cos(steering_angle) + F_xf * l_f * np.sin(steering_angle) - F_yr * l_r) / I_z

    # f = np.array([
    #     x_dot,
    #     y_dot,
    #     vx_dot,
    #     vy_dot,
    #     steering_dot,
    #     yaw_dot,
    #     yaw_rate_dot,
    # ])
    #
    # x = np.array([
    #     x_pos,
    #     y_pos,
    #     vx,
    #     vy,
    #     steering_angle,
    #     yaw_angle,
    #     yaw_rate,
    # ])

    # Integrate velocities
    vx_next = vx + vx_dot * dt
    vy_next = vy + vy_dot * dt

    # Pacejka update
    x_std = np.array([
        x_pos + x_dot * dt,
        y_pos + y_dot * dt,
        steering_angle + steering_dot * dt,
        np.hypot(vx_next, vy_next),
        yaw_angle + yaw_dot * dt,
        yaw_rate + yaw_rate_dot * dt,
        np.arctan2(vy_next, vx_next)
    ])

    # Kinematic update
    x_kin = vehicle_dynamics_st_update_k(x, u, l_r, wheelbase, dt)

    # Mix
    w_std = 0.5 * (1.0 + np.tanh((speed - v_b) / v_s))
    w_kin = 1.0 - w_std
    if speed < v_min:
        w_std = 0.0
        w_kin = 1.0

    x_next = w_std * x_std + w_kin * x_kin

    return x_next, np.array([vx_dot, vy_dot])
