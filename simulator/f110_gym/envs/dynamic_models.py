import time
import unittest

import numpy as np
from numba import njit
import math


@njit
def accl_constraints(vel, accl, v_switch, a_max, d_max, v_min, v_max):
    """Acceleration constraints, adjusts the acceleration based on constraints.

    Args:
        vel (float): current velocity of the vehicle
        accl (float): unconstraint desired acceleration
        v_switch (float): switching velocity (velocity at which the acceleration is no longer able to
            create wheel spin)
        a_max (float): maximum allowed acceleration
        v_min (float): minimum allowed velocity
        v_max (float): maximum allowed velocity

    Returns:
        accl (float): adjusted acceleration
    """

    # positive accl limit
    if vel > v_switch:
        pos_limit = a_max * v_switch / vel
    else:
        pos_limit = a_max

    # accl limit reached?
    if (vel <= v_min and accl <= 0) or (vel >= v_max and accl >= 0):
        accl = 0.
    elif accl <= d_max:
        accl = d_max
    elif accl >= pos_limit:
        accl = pos_limit
    return accl


@njit
def steering_constraint(steering_angle, steering_velocity, s_min, s_max, sv_min, sv_max):
    """Steering constraints, adjusts the steering velocity based on constraints.

    Args:
        steering_angle (float): current steering_angle of the vehicle
        steering_velocity (float): unconstraint desired steering_velocity
        s_min (float): minimum steering angle
        s_max (float): maximum steering angle
        sv_min (float): minimum steering velocity
        sv_max (float): maximum steering velocity

    Returns:
        steering_velocity (float): adjusted steering velocity
    """

    # constraint steering velocity
    if (steering_angle <= s_min and steering_velocity <= 0) or (steering_angle >= s_max and steering_velocity >= 0):
        steering_velocity = 0.
    elif steering_velocity <= sv_min:
        steering_velocity = sv_min
    elif steering_velocity >= sv_max:
        steering_velocity = sv_max

    return steering_velocity


@njit
def vehicle_dynamics_ks(x, u_init, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max,
                        d_max,
                        v_min, v_max):
    """Single Track Kinematic Vehicle Dynamics.

    Args:
        x (numpy.ndarray (3, )): vehicle state vector (x1, x2, x3, x4, x5)
            x1: x position in global coordinates
            x2: y position in global coordinates
            x3: steering angle of front wheels
            x4: velocity in x direction
            x5: yaw angle
        u (numpy.ndarray (2, )): control input vector (u1, u2)
            u1: steering angle velocity of front wheels
            u2: longitudinal acceleration

    Returns:
        f (numpy.ndarray): right hand side of differential equations
    """
    # wheelbase
    lwb = lf + lr

    # constraints
    u = np.array([steering_constraint(x[2], u_init[0], s_min, s_max, sv_min, sv_max),
                  accl_constraints(x[3], u_init[1], v_switch, a_max, d_max, v_min, v_max)])

    # system dynamics
    f = np.array([x[3] * np.cos(x[4]),
                  x[3] * np.sin(x[4]),
                  u[0],
                  u[1],
                  x[3] / lwb * np.tan(x[2])])
    return f


@njit
def vehicle_dynamics_st(x, u_init, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max,
                        d_max,
                        v_min, v_max):
    """Single Track Dynamic Vehicle Dynamics.

    Args:
        x (numpy.ndarray (3, )): vehicle state vector (x1, x2, x3, x4, x5, x6, x7)
            x1: x position in global coordinates
            x2: y position in global coordinates
            x3: steering angle of front wheels
            x4: velocity, orientation dependent on slip angle x7
            x5: yaw angle
            x6: yaw rate
            x7: slip angle at vehicle center
        u (numpy.ndarray (2, )): control input vector (u1, u2)
            u1: steering angle velocity of front wheels
            u2: longitudinal acceleration

    Returns:
        f (numpy.ndarray): right hand side of differential equations
    """

    # gravity constant m/s^2
    g = 9.81

    # constraints
    u = np.array(
        [
            steering_constraint(x[2], u_init[0], s_min, s_max, sv_min, sv_max),
            accl_constraints(x[3], u_init[1], v_switch, a_max, d_max, v_min, v_max)
        ]
    )

    # switch to kinematic model for small velocities
    if x[3] < 1:
        # wheelbase
        lwb = lf + lr

        # system dynamics
        x_ks = x[0:5]
        f_ks = vehicle_dynamics_ks(x_ks, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch,
                                   a_max, d_max, v_min, v_max)
        f = np.hstack((f_ks, np.array([u[1] / lwb * np.tan(x[2]) + x[3] / (lwb * np.cos(x[2]) ** 2) * u[0],
                                       0])))

    else:
        # system dynamics
        f = np.array([
            x[3] * np.cos(x[6] + x[4]),
            x[3] * np.sin(x[6] + x[4]),
            u[0],
            u[1],
            x[5],
            -mu * m / (x[3] * I * (lr + lf)) * (
                    lf ** 2 * C_Sf * (g * lr - u[1] * h) + lr ** 2 * C_Sr * (g * lf + u[1] * h)) * x[5] \
            + mu * m / (I * (lr + lf)) * (lr * C_Sr * (g * lf + u[1] * h) - lf * C_Sf * (g * lr - u[1] * h)) * x[6] \
            + mu * m / (I * (lr + lf)) * lf * C_Sf * (g * lr - u[1] * h) * x[2],
            (mu / (x[3] ** 2 * (lr + lf) + 1e-5) * (
                    C_Sr * (g * lf + u[1] * h) * lr - C_Sf * (g * lr - u[1] * h) * lf) - 1) *
            x[5] \
            - mu / (x[3] * (lr + lf)) * (C_Sr * (g * lf + u[1] * h) + C_Sf * (g * lr - u[1] * h)) * x[6] \
            + mu / (x[3] * (lr + lf)) * (C_Sf * (g * lr - u[1] * h)) * x[2]])

    return f


# @njit(cache=True)
# def vehicle_dynamics_st(x, u_init, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max,
#                         v_min, v_max):
#     """
#     Single Track Dynamic Vehicle Dynamics with Fiala Tire Model.
#
#     Args:
#         x (numpy.ndarray (7, )): vehicle state vector (x1, x2, x3, x4, x5, x6, x7)
#             x1: x position in global coordinates
#             x2: y position in global coordinates
#             x3: steering angle of front wheels
#             x4: velocity, orientation dependent on slip angle x7
#             x5: yaw angle
#             x6: yaw rate
#             x7: slip angle at vehicle center
#         u_init (numpy.ndarray (2, )): control input vector (u1, u2)
#             u1: steering angle velocity of front wheels
#             u2: longitudinal acceleration
#
#     Returns:
#         f (numpy.ndarray): right hand side of differential equations
#     """
#
#     # Gravity constant
#     g = 9.81
#
#     # Constraint control inputs
#     u = np.array([
#         steering_constraint(x[2], u_init[0], s_min, s_max, sv_min, sv_max),
#         accl_constraints(x[3], u_init[1], v_switch, a_max, v_min, v_max)
#     ])
#
#     # Calculate slip angles using Fiala tire model for nonlinear tire forces
#     if x[3] < 1:
#         # Low-speed kinematic model (unchanged)
#         lwb = lf + lr
#         x_ks = x[0:5]
#         f_ks = vehicle_dynamics_ks(x_ks, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch,
#                                    a_max, v_min, v_max)
#         f = np.hstack((f_ks, np.array([u[1] / lwb * np.tan(x[2]) + x[3] / (lwb * np.cos(x[2]) ** 2) * u[0], 0])))
#
#     else:
#         # Compute slip angles at the front and rear
#         alpha_f = u[0] - np.arctan2(x[5] * lf + x[3] * np.sin(x[6]), x[3] * np.cos(x[6]))
#         alpha_r = -np.arctan2(x[5] * lr - x[3] * np.sin(x[6]), x[3] * np.cos(x[6]))
#
#         # Fiala tire model for lateral tire forces at the front and rear
#         def fiala_tire_model(C, alpha, mu, fz):
#             alpha_slip = np.arctan(3 * mu * fz / C)
#             if abs(alpha) < alpha_slip:
#                 return -C * np.tan(alpha) + (C ** 2 / (3 * mu * fz)) * abs(np.tan(alpha)) * np.tan(alpha) - (
#                             C ** 3 / (27 * (mu ** 2) * (fz ** 2))) * (np.tan(alpha) ** 3)
#             else:
#                 return -mu * fz * np.sign(alpha)
#
#         # Normal load on front and rear tires
#         fz_f = m * (-u[1] * h + g * lr) / (lr + lf)
#         fz_r = m * (u[1] * h + g * lf) / (lr + lf)
#
#         # Calculate lateral forces using Fiala model
#         F_yf = -fiala_tire_model(C_Sf, alpha_f, mu, fz_f)
#         F_yr = -fiala_tire_model(C_Sr, alpha_r, mu, fz_r)
#
#         # System dynamics with Fiala tire forces
#         f = np.array([
#             x[3] * np.cos(x[6] + x[4]),  # x1_dot
#             x[3] * np.sin(x[6] + x[4]),  # x2_dot
#             u[0],  # x3_dot
#             u[1],  # x4_dot
#             x[5],  # x5_dot
#             (lf * F_yf - lr * F_yr) / I,  # x6_dot (yaw rate)
#             (F_yf + F_yr) / (m * x[3] + 1e-5) - x[6]  # x7_dot (slip angle at vehicle center)
#         ])
#
#     return f


@njit(cache=True)
def handle_vehicle_collision(x1, x2, mass1, mass2, damping_factor=0.5):
    """Symmetrical collision response between two vehicles, with correct directional velocity adjustments.

    Args:
        x1, x2 (numpy.ndarray): state vectors of vehicle 1 and vehicle 2.
        mass1, mass2 (float): masses of vehicle 1 and vehicle 2.
        damping_factor (float): velocity reduction factor on collision.

    Modifies x1, x2 in place to apply symmetrical collision response.
    """
    # Calculate the collision direction vector from x1 to x2
    collision_vector = np.array([x2[0] - x1[0], x2[1] - x1[1]])
    collision_norm = np.linalg.norm(collision_vector)
    if collision_norm == 0:
        return x1, x2  # Avoid division by zero if vehicles overlap exactly
    collision_direction = collision_vector / collision_norm

    # Project each vehicle's velocity onto the collision direction
    v1 = np.array([x1[3] * np.cos(x1[4]), x1[3] * np.sin(x1[4])])  # Velocity vector of vehicle 1
    v2 = np.array([x2[3] * np.cos(x2[4]), x2[3] * np.sin(x2[4])])  # Velocity vector of vehicle 2

    # Calculate relative velocity along the collision direction
    v1_along_collision = np.dot(v1, collision_direction)
    v2_along_collision = np.dot(v2, collision_direction)
    relative_velocity = v1_along_collision - v2_along_collision

    # Calculate impulse for symmetrical momentum transfer along the collision direction
    impulse_magnitude = damping_factor * relative_velocity
    impulse_vector = impulse_magnitude * collision_direction

    # Apply opposite impulses based on relative velocities
    new_v1 = v1 - (impulse_vector / mass1)  # Vehicle 1 slows down if moving faster
    new_v2 = v2 + (impulse_vector / mass2)  # Vehicle 2 speeds up if hit by faster vehicle

    # Convert the updated velocities back to speed and direction (magnitude and angle)
    x1[3] = np.linalg.norm(new_v1)  # New speed for vehicle 1
    x1[4] = np.arctan2(new_v1[1], new_v1[0])  # New direction for vehicle 1

    x2[3] = np.linalg.norm(new_v2)  # New speed for vehicle 2
    x2[4] = np.arctan2(new_v2[1], new_v2[0])  # New direction for vehicle 2

    # Optional: Apply slight rotational effects for more realism
    x1[5] += 0.1 * damping_factor  # Slight yaw adjustment for vehicle 1
    x2[5] -= 0.1 * damping_factor  # Slight yaw adjustment for vehicle 2
    return x1, x2


@njit(cache=True)
def handle_wall_collision(x, damping_factor=0.8, push_back_distance=0.5):
    """Handles collision between a vehicle and wall.

    Args:
        x (numpy.ndarray): state vector of the vehicle.
        track_limits (tuple): limits for the (x, y) boundaries as (x_limit, y_limit).
        damping_factor (float): factor by which the velocity is reduced on collision.

    Modifies x in place to apply wall collision response.
    """
    # Check if the vehicle is outside the track limits
    # Reverse the velocity and apply damping
    x[3] *= -damping_factor
    x[5] = 0  # Zero yaw rate to stop rotational movement
    x[6] = 0  # Zero slip angle for stability
    # move the vehicle back to the track limits and a bit beyiong
    push_back_vector = np.array([
        -push_back_distance * np.cos(x[4]),  # move backward in x direction
        -push_back_distance * np.sin(x[4])  # move backward in y direction
    ])
    # Apply the push-back to the position
    x[0] += push_back_vector[0]
    x[1] += push_back_vector[1]

    return x


# @njit(cache=True)
# def pid(speed, steer, current_speed, current_steer, max_sv, max_a, max_d, max_v, min_v):
#     # ... (Steering logic) ...
#     steer_diff = steer - current_steer
#
#     # F1TENTH Steering Gain
#     # 20.0 is good. If you feel the car "lagging" in chicances, go to 25.0.
#     kp_steer = 20.0
#     sv = kp_steer * steer_diff
#
#     if sv > max_sv:
#         sv = max_sv
#     elif sv < -max_sv:
#         sv = -max_sv
#
#     # ... (Speed logic) ...
#     vel_diff = speed - current_speed
#
#     # F1TENTH Speed Gain (TUNED)
#     # Lowered from 5.0 to 2.5 to prevent saturation.
#     # This gives the Agent a linear control range of ~1.5 m/s error.
#     kp_acc = 2.5
#
#     accl = kp_acc * vel_diff
#
#     # Asymmetric clamping (simulating F1TENTH motor limits)
#     # Usually max acceleration is higher than max braking due to friction
#     if accl > max_a:
#         accl = max_a
#     elif accl < max_d:
#         accl = max_d
#
#     return accl, sv

def pid(speed, steer, current_speed, current_steer, max_sv):
    """Basic controller for speed/steer -> accl./steer vel.

    Args:
        speed (float): desired input speed
        steer (float): desired input steering angle

    Returns:
        accl (float): desired input acceleration
        sv (float): desired input steering velocity
    """
    # steering (bang-bang controller)
    steer_diff = steer - current_steer
    if np.fabs(steer_diff) > 1e-3:
        sv = (steer_diff / np.fabs(steer_diff)) * max_sv
    else:
        sv = 0.0

    # speed
    kp = 3.7 / 0.5

    vel_diff = speed - current_speed
    accl = kp * vel_diff

    return accl, sv


def func_KS(x, t, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max, v_min, v_max):
    f = vehicle_dynamics_ks(x, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max, v_min,
                            v_max)
    return f


def func_ST(x, t, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max, v_min, v_max):
    f = vehicle_dynamics_st(x, u, mu, C_Sf, C_Sr, lf, lr, h, m, I, s_min, s_max, sv_min, sv_max, v_switch, a_max, v_min,
                            v_max)
    return f


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        # test params
        self.mu = 1.0489
        self.C_Sf = 21.92 / 1.0489
        self.C_Sr = 21.92 / 1.0489
        self.lf = 0.3048 * 3.793293
        self.lr = 0.3048 * 4.667707
        self.h = 0.3048 * 2.01355
        self.m = 4.4482216152605 / 0.3048 * 74.91452
        self.I = 4.4482216152605 * 0.3048 * 1321.416

        # steering constraints
        self.s_min = -1.066  # minimum steering angle [rad]
        self.s_max = 1.066  # maximum steering angle [rad]
        self.sv_min = -0.4  # minimum steering velocity [rad/s]
        self.sv_max = 0.4  # maximum steering velocity [rad/s]

        # longitudinal constraints
        self.v_min = -13.6  # minimum velocity [m/s]
        self.v_max = 50.8  # minimum velocity [m/s]
        self.v_switch = 7.319  # switching velocity [m/s]
        self.a_max = 11.5  # maximum absolute acceleration [m/s^2]

    def test_derivatives(self):
        # ground truth derivatives
        f_ks_gt = [16.3475935934250209, 0.4819314886013121, 0.1500000000000000, 5.1464424102339752, 0.2401426578627629]
        f_st_gt = [15.7213512030862397, 0.0925527979719355, 0.1500000000000000, 5.3536773276413925, 0.0529001056654038,
                   0.6435589397748606, 0.0313297971641291]

        # system dynamics
        g = 9.81
        x_ks = np.array(
            [3.9579422297936526, 0.0391650102771405, 0.0378491427211811, 16.3546957860883566, 0.0294717351052816])
        x_st = np.array(
            [2.0233348142065677, 0.0041907137716636, 0.0197545248559617, 15.7216236334290116, 0.0025857914776859,
             0.0529001056654038, 0.0033012170610298])
        v_delta = 0.15
        acc = 0.63 * g
        u = np.array([v_delta, acc])

        f_ks = vehicle_dynamics_ks(x_ks, u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I,
                                   self.s_min, self.s_max, self.sv_min, self.sv_max, self.v_switch, self.a_max,
                                   self.v_min, self.v_max)
        f_st = vehicle_dynamics_st(x_st, u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I,
                                   self.s_min, self.s_max, self.sv_min, self.sv_max, self.v_switch, self.a_max,
                                   self.v_min, self.v_max)

        start = time.time()
        for i in range(10000):
            f_st = vehicle_dynamics_st(x_st, u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I,
                                       self.s_min, self.s_max, self.sv_min, self.sv_max, self.v_switch, self.a_max,
                                       self.v_min, self.v_max)
        duration = time.time() - start
        avg_fps = 10000 / duration

        self.assertAlmostEqual(np.max(np.abs(f_ks_gt - f_ks)), 0.)
        self.assertAlmostEqual(np.max(np.abs(f_st_gt - f_st)), 0.)
        self.assertGreater(avg_fps, 5000)

    def test_zeroinit_roll(self):
        from scipy.integrate import odeint

        # testing for zero initial state, zero input singularities
        g = 9.81
        t_start = 0.
        t_final = 1.
        delta0 = 0.
        vel0 = 0.
        Psi0 = 0.
        dotPsi0 = 0.
        beta0 = 0.
        sy0 = 0.
        initial_state = [0, sy0, delta0, vel0, Psi0, dotPsi0, beta0]

        x0_KS = np.array(initial_state[0:5])
        x0_ST = np.array(initial_state)

        # time vector
        t = np.arange(t_start, t_final, 1e-4)

        # set input: rolling car (velocity should stay constant)
        u = np.array([0., 0.])

        # simulate single-track model
        x_roll_st = odeint(func_ST, x0_ST, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))
        # simulate kinematic single-track model
        x_roll_ks = odeint(func_KS, x0_KS, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))

        self.assertTrue(all(x_roll_st[-1] == x0_ST))
        self.assertTrue(all(x_roll_ks[-1] == x0_KS))

    def test_zeroinit_dec(self):
        from scipy.integrate import odeint

        # testing for zero initial state, decelerating input singularities
        g = 9.81
        t_start = 0.
        t_final = 1.
        delta0 = 0.
        vel0 = 0.
        Psi0 = 0.
        dotPsi0 = 0.
        beta0 = 0.
        sy0 = 0.
        initial_state = [0, sy0, delta0, vel0, Psi0, dotPsi0, beta0]

        x0_KS = np.array(initial_state[0:5])
        x0_ST = np.array(initial_state)

        # time vector
        t = np.arange(t_start, t_final, 1e-4)

        # set decel input
        u = np.array([0., -0.7 * g])

        # simulate single-track model
        x_dec_st = odeint(func_ST, x0_ST, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))
        # simulate kinematic single-track model
        x_dec_ks = odeint(func_KS, x0_KS, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))

        # ground truth for single-track model
        x_dec_st_gt = [-3.4335000000000013, 0.0000000000000000, 0.0000000000000000, -6.8670000000000018,
                       0.0000000000000000, 0.0000000000000000, 0.0000000000000000]
        # ground truth for kinematic single-track model
        x_dec_ks_gt = [-3.4335000000000013, 0.0000000000000000, 0.0000000000000000, -6.8670000000000018,
                       0.0000000000000000]

        self.assertTrue(all(abs(x_dec_st[-1] - x_dec_st_gt) < 1e-2))
        self.assertTrue(all(abs(x_dec_ks[-1] - x_dec_ks_gt) < 1e-2))

    def test_zeroinit_acc(self):
        from scipy.integrate import odeint

        # testing for zero initial state, accelerating with left steer input singularities
        # wheel spin and velocity should increase more wheel spin at rear
        g = 9.81
        t_start = 0.
        t_final = 1.
        delta0 = 0.
        vel0 = 0.
        Psi0 = 0.
        dotPsi0 = 0.
        beta0 = 0.
        sy0 = 0.
        initial_state = [0, sy0, delta0, vel0, Psi0, dotPsi0, beta0]

        x0_KS = np.array(initial_state[0:5])
        x0_ST = np.array(initial_state)

        # time vector
        t = np.arange(t_start, t_final, 1e-4)

        # set decel input
        u = np.array([0.15, 0.63 * g])

        # simulate single-track model
        x_acc_st = odeint(func_ST, x0_ST, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))
        # simulate kinematic single-track model
        x_acc_ks = odeint(func_KS, x0_KS, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))

        # ground truth for single-track model
        x_acc_st_gt = [3.0731976046859715, 0.2869835398304389, 0.1500000000000000, 6.1802999999999999,
                       0.1097747074946325, 0.3248268063223301, 0.0697547542798040]
        # ground truth for kinematic single-track model
        x_acc_ks_gt = [3.0845676868494927, 0.1484249221523042, 0.1500000000000000, 6.1803000000000017,
                       0.1203664469224163]

        self.assertTrue(all(abs(x_acc_st[-1] - x_acc_st_gt) < 1e-2))
        self.assertTrue(all(abs(x_acc_ks[-1] - x_acc_ks_gt) < 1e-2))

    def test_zeroinit_rollleft(self):
        from scipy.integrate import odeint

        # testing for zero initial state, rolling and steering left input singularities
        g = 9.81
        t_start = 0.
        t_final = 1.
        delta0 = 0.
        vel0 = 0.
        Psi0 = 0.
        dotPsi0 = 0.
        beta0 = 0.
        sy0 = 0.
        initial_state = [0, sy0, delta0, vel0, Psi0, dotPsi0, beta0]

        x0_KS = np.array(initial_state[0:5])
        x0_ST = np.array(initial_state)

        # time vector
        t = np.arange(t_start, t_final, 1e-4)

        # set decel input
        u = np.array([0.15, 0.])

        # simulate single-track model
        x_left_st = odeint(func_ST, x0_ST, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))
        # simulate kinematic single-track model
        x_left_ks = odeint(func_KS, x0_KS, t, args=(
            u, self.mu, self.C_Sf, self.C_Sr, self.lf, self.lr, self.h, self.m, self.I, self.s_min, self.s_max,
            self.sv_min,
            self.sv_max, self.v_switch, self.a_max, self.v_min, self.v_max))

        # ground truth for single-track model
        x_left_st_gt = [0.0000000000000000, 0.0000000000000000, 0.1500000000000000, 0.0000000000000000,
                        0.0000000000000000, 0.0000000000000000, 0.0000000000000000]
        # ground truth for kinematic single-track model
        x_left_ks_gt = [0.0000000000000000, 0.0000000000000000, 0.1500000000000000, 0.0000000000000000,
                        0.0000000000000000]

        self.assertTrue(all(abs(x_left_st[-1] - x_left_st_gt) < 1e-2))
        self.assertTrue(all(abs(x_left_ks[-1] - x_left_ks_gt) < 1e-2))


if __name__ == '__main__':
    unittest.main()
