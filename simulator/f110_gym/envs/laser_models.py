import os

import numpy as np
import yaml
from PIL import Image
from numba import njit, prange, jit

from f110_gym.envs.env_utils import xy_2_rc, cross, are_collinear


def get_dt(bitmap, resolution):
    """ Distance transformation of the input bitmap.

    Uses scipy.ndimage, cannot be JITted.

    Args:
        - bitmap (numpy.ndarray, (n, m)): input binary bitmap of the environment, where 0 is obstacles, and 255 (or
            anything > 0) is freespace
        - resolution (float): resolution of the input bitmap (m/cell)

    Returns: dt (numpy.ndarray, (n, m)): output distance matrix, where each cell has the corresponding distance (in
    meters) to the closest obstacle
    """
    from scipy.ndimage import distance_transform_edt as edt
    dt = resolution * edt(bitmap)
    print('Distance transform calculated.')
    return dt


@njit(cache=True)
def distance_transform_vectorized(x, y, orig_x, orig_y, orig_c, orig_s, height, width, resolution, dt):
    """Vectorized lookup of distances in the distance matrix.

    Args:
        x (np.array): x coordinates of points (m)
        y (np.array): y coordinates of points (m)
        orig_x (float): x coordinate of the map origin (m)
        orig_y (float): y coordinate of the map origin (m)
        orig_c (float): cosine of the map origin rotation
        orig_s (float): sine of the map origin rotation
        height (int): height of the map in cells
        width (int): width of the map in cells
        resolution (float): resolution of the map in meters/cell
        dt (numpy.ndarray (height, width)): distance transform matrix

    Returns:
        distances (np.array): distances to the nearest obstacle from the points (x, y)
    """
    x_trans = x - orig_x
    y_trans = y - orig_y

    # Rotation
    x_rot = x_trans * orig_c + y_trans * orig_s
    y_rot = -x_trans * orig_s + y_trans * orig_c

    # Compute cell indices
    c = (x_rot / resolution).astype(np.int32)
    r = (y_rot / resolution).astype(np.int32)

    # clip c and r to  valid range
    c = np.clip(c, 0, width - 1)
    r = np.clip(r, 0, height - 1)

    distances = np.empty_like(x, dtype=np.float32)

    for i in prange(len(x)):
        distances[i] = dt[r[i], c[i]]
    return distances


@njit(cache=True)
def trace_ray_vectorized(sine, cosine, x_init, y_init, eps, height, width, resolution, dt, max_range, orig_x, orig_y,
                         orig_c, orig_s):
    """Vectorized ray tracing to find the length of multiple rays at specific scan angles.

    Args:
        sine (np.array): sin(theta) for each ray direction
        cosine (np.array): cos(theta) for each ray direction
        x_init (float): initial x-coordinate of all rays
        y_init (float): initial y-coordinate of all rays
        eps (float): threshold for stopping the ray
        height (int): height of the map in cells
        width (int): width of the map in cells
        resolution (float): resolution of the map in meters/cell
        dt (numpy.ndarray): distance transform matrix (height, width)
        max_range (float): maximum range of the ray (m)
        orig_x (float): x coordinate of the map origin (m)
        orig_y (float): y coordinate of the map origin (m)
        orig_c (float): cosine of the map origin rotation
        orig_s (float): sine of the map origin rotation

    Returns:
        total_dist (np.array): total distance for each ray until it stops
    """

    num_rays = sine.shape[0]
    # Compute initial distances to obstacles
    x = np.full(num_rays, x_init, dtype=np.float32)
    y = np.full(num_rays, y_init, dtype=np.float32)

    dist_to_nearest = distance_transform_vectorized(x, y, orig_x, orig_y, orig_c, orig_s, height, width, resolution, dt)
    # dist_to_nearest = np.full(num_rays, 0.0)
    # total_dist = np.full(num_rays, 0.0)
    total_dist = dist_to_nearest.copy()

    # Active mask for rays still propagating
    # active = np.full(num_rays, True)
    active = (dist_to_nearest > eps) & (total_dist <= max_range)

    # Iterate while there are active rays
    while np.any(active):
        # Move only active rays
        x += dist_to_nearest * cosine
        y += dist_to_nearest * sine

        # Update distance to the nearest obstacle
        dist_to_nearest[active] = \
            distance_transform_vectorized(x, y, orig_x, orig_y, orig_c, orig_s, height, width, resolution, dt)[active]

        # Update total traveled distance
        total_dist[active] += dist_to_nearest[active]

        # Update active mask
        active = (dist_to_nearest > eps) & (total_dist <= max_range)

    return total_dist


@njit(cache=True)
def get_scan(pose, theta_dis, fov, num_beams, theta_index_increment, sines_lookup, cosines_lookup,
             orig_x, orig_y, height, width, resolution, occupancy_grid, max_range):
    theta_index = theta_dis * (pose[2] - fov / 2.0) / (2.0 * np.pi)
    theta_index = np.fmod(theta_index, theta_dis)
    while theta_index < 0:
        theta_index += theta_dis

    beam_indices = (theta_index + np.arange(num_beams) * theta_index_increment) % theta_dis
    beam_indices = beam_indices.astype(np.int32)

    sines = sines_lookup[beam_indices]
    cosines = cosines_lookup[beam_indices]

    scan = trace_ray_dda_vectorized(
        sines, cosines, pose[0], pose[1], height, width, resolution,
        occupancy_grid, max_range, orig_x, orig_y
    )

    return scan


@njit(cache=True)
def trace_ray_dda_vectorized(sines, cosines, x0, y0, height, width, resolution,
                              occupancy_grid, max_range, origin_x, origin_y):
    n = len(sines)
    scan = np.empty(n, dtype=np.float32)

    for i in range(n):
        dx = cosines[i]
        dy = sines[i]

        x = x0
        y = y0

        if dx == 0.0:
            dx = 1e-8
        if dy == 0.0:
            dy = 1e-8

        map_x = int((x - origin_x) / resolution)
        map_y = int((y - origin_y) / resolution)

        step_x = 1 if dx > 0 else -1
        step_y = 1 if dy > 0 else -1

        delta_dist_x = resolution / abs(dx)
        delta_dist_y = resolution / abs(dy)

        if dx > 0:
            next_x = (map_x + 1) * resolution + origin_x
        else:
            next_x = map_x * resolution + origin_x
        t_max_x = (next_x - x) / dx

        if dy > 0:
            next_y = (map_y + 1) * resolution + origin_y
        else:
            next_y = map_y * resolution + origin_y
        t_max_y = (next_y - y) / dy

        total_dist = 0.0

        while total_dist < max_range:
            if t_max_x < t_max_y:
                map_x += step_x
                total_dist = t_max_x
                t_max_x += delta_dist_x
            else:
                map_y += step_y
                total_dist = t_max_y
                t_max_y += delta_dist_y

            if map_x < 0 or map_x >= width or map_y < 0 or map_y >= height:
                break

            if occupancy_grid[map_y, map_x] == 0:
                break  # obstacle hit

        scan[i] = min(total_dist, max_range)

    return scan

# @njit(cache=True)
# def get_scan(pose, theta_dis, fov, num_beams, theta_index_increment, sines, cosines, eps, orig_x, orig_y, orig_c,
#              orig_s, height, width, resolution, dt, max_range):
#     """Perform the scan for each discrete angle of each beam of the laser.
#
#     Loop heavy, should be JITted
#
#     Args:
#         pose (numpy.ndarray(3, )): current pose of the scan frame in the map
#         theta_dis (int): number of steps to discretize the angles between 0 and 2pi for look up
#         fov (float): field of view of the laser scan
#         num_beams (int): number of beams in the scan
#         theta_index_increment (float): increment between angle indices after discretization
#         sines (numpy.ndarray (n, )): pre-calculated sines of the angle array
#         cosines (numpy.ndarray (n, )): pre-calculated cosines ...
#         eps (float): epsilon for distance transform
#         orig_x (float): x coordinate of the map origin (m)
#         orig_y (float): y coordinate of the map origin (m)
#         orig_c (float): cosine of the map origin rotation
#         orig_s (float): sine of the map origin rotation
#         height (int): height of the map in cells
#         width (int): width of the map in cells
#         resolution (float): resolution of the map in meters/cell
#         dt (numpy.ndarray (height, width)): distance transform matrix
#         max_range (float): maximum range of the laser
#
#     Returns:
#         scan (numpy.ndarray(n, )): resulting laser scan at the pose, n=num_beams
#     """
#     theta_index = theta_dis * (pose[2] - fov / 2.0) / (2.0 * np.pi)
#     theta_index = np.fmod(theta_index, theta_dis)
#     while theta_index < 0:
#         theta_index += theta_dis
#
#     # Calculate the indices of the beams
#     theta_index = (theta_index + np.arange(num_beams) * theta_index_increment) % theta_dis
#     theta_index_idx = theta_index.astype(np.int32)
#
#     # Select the corresponding sines and cosines
#     sines = sines[theta_index_idx]
#     cosines = cosines[theta_index_idx]
#
#     scan = trace_ray_vectorized(sines, cosines, pose[0], pose[1], eps, height, width, resolution, dt, max_range,
#                                 orig_x, orig_y, orig_c, orig_s)
#
#     scan = np.clip(scan, 0.0, max_range)
#
#     return scan


@njit(cache=True)
def check_ttc_jit(scan, vel, scan_angles, cosines, side_distances, ttc_thresh):
    """Checks the iTTC of each beam in a scan for collision with environment.

    Args:
        scan (np.ndarray(num_beams, )): current scan to check
        vel (float): current velocity
        scan_angles (np.ndarray(num_beams, )): precomped angles of each beam
        cosines (np.ndarray(num_beams, )): precomped cosines of the scan angles
        side_distances (np.ndarray(num_beams, )): precomped distances at each beam from the laser to the sides of the car
        ttc_thresh (float): threshold for iTTC for collision

    Returns:
        in_collision (bool): whether vehicle is in collision with environment
        collision_angle (float): at which angle the collision happened
    """
    in_collision = False
    if vel != 0.0:
        num_beams = scan.shape[0]
        for i in range(num_beams):
            proj_vel = vel * cosines[i]
            ttc = (scan[i] - side_distances[i]) / proj_vel
            if (ttc < ttc_thresh) and (ttc >= 0.0):
                in_collision = True
                break
    return in_collision


@njit(cache=True)
def get_range(pose, beam_theta, va, vb):
    """Get the distance at a beam angle to the vector formed by two of the four vertices of a vehicle.

    Args:
        pose (np.ndarray(3, )): pose of the scanning vehicle
        beam_theta (float): angle of the current beam (world frame)
        va, vb (np.ndarray(2, )): the two vertices forming an edge

    Returns:
        distance (float): smallest distance at beam theta from scanning pose to edge
    """
    o = pose[0:2]
    v1 = o - va
    v2 = vb - va
    v3 = np.array([np.cos(beam_theta + np.pi / 2.), np.sin(beam_theta + np.pi / 2.)])

    denom = v2.dot(v3)
    distance = np.inf

    if np.fabs(denom) > 0.0:
        d1 = cross(v2, v1) / denom
        d2 = v1.dot(v3) / denom
        if d1 >= 0.0 and 0.0 <= d2 <= 1.0:
            distance = d1
    elif are_collinear(o, va, vb):
        da = np.linalg.norm(va - o)
        db = np.linalg.norm(vb - o)
        distance = min(da, db)

    return distance


@njit(cache=True)
def get_blocked_view_indices(pose, vertices, scan_angles):
    """Get the indices of the start and end of blocked fov in scans by another vehicle.

    Args:
        pose (np.ndarray(3, )): pose of the scanning vehicle
        vertices (np.ndarray(4, 2)): four vertices of a vehicle pose
        scan_angles (np.ndarray(num_beams, )): corresponding beam angles
    """
    # find four vectors formed by pose and 4 vertices:
    vecs = vertices - pose[:2]
    vec_sq = np.square(vecs)
    norms = np.sqrt(vec_sq[:, 0] + vec_sq[:, 1])
    unit_vecs = vecs / norms.reshape(norms.shape[0], 1)

    # find angles between all four and pose vector
    ego_x_vec = np.array([[np.cos(pose[2])], [np.sin(pose[2])]])

    angles_with_x = np.empty((4,))
    for i in range(4):
        angle = np.arctan2(ego_x_vec[1], ego_x_vec[0]) - np.arctan2(unit_vecs[i, 1], unit_vecs[i, 0])
        if angle > np.pi:
            angle = angle - 2 * np.pi
        elif angle < -np.pi:
            angle = angle + 2 * np.pi
        angles_with_x[i] = -angle[0]

    ind1 = int(np.argmin(np.abs(scan_angles - angles_with_x[0])))
    ind2 = int(np.argmin(np.abs(scan_angles - angles_with_x[1])))
    ind3 = int(np.argmin(np.abs(scan_angles - angles_with_x[2])))
    ind4 = int(np.argmin(np.abs(scan_angles - angles_with_x[3])))
    indices = [ind1, ind2, ind3, ind4]
    return min(indices), max(indices)


@njit(cache=True)
def ray_cast(pose, scan, scan_angles, vertices):
    """Modify a scan by ray casting onto another agents.py's four vertices.

    Args:
        pose (np.ndarray(3, )): pose of the vehicle performing scan
        scan (np.ndarray(num_beams, )): original scan to modify
        scan_angles (np.ndarray(num_beams, )): corresponding beam angles
        vertices (np.ndarray(4, 2)): four vertices of a vehicle pose
    
    Returns:
        new_scan (np.ndarray(num_beams, )): modified scan
    """
    # pad vertices so loops around
    looped_vertices = np.empty((5, 2))
    looped_vertices[0:4, :] = vertices
    looped_vertices[4, :] = vertices[0, :]

    min_ind, max_ind = get_blocked_view_indices(pose, vertices, scan_angles)
    # looping over beams
    for i in range(min_ind, max_ind + 1):
        # looping over vertices
        for j in range(4):
            # check if original scan is longer than ray casted distance
            scan_range = get_range(pose, pose[2] + scan_angles[i], looped_vertices[j, :], looped_vertices[j + 1, :])
            if scan_range < scan[i]:
                scan[i] = scan_range
    return scan


class ScanSimulator2D(object):
    """2D LIDAR scan simulator class.

    Attributes:
        num_beams (int): number of beams in the scan
        fov (float): field of view of the laser scan
        eps (float, default=0.0001): ray tracing iteration termination condition
        theta_dis (int, default=2000): number of steps to discretize the angles between 0 and 2pi for look up
        max_range (float, default=30.0): maximum range of the laser
    """

    def __init__(self, num_beams, fov, eps=0.0001, theta_dis=2000, max_range=10.0):
        # initialization 
        self.num_beams = num_beams
        self.fov = fov.astype(np.float32)
        self.eps = np.array(eps, dtype=np.float32)
        self.theta_dis = theta_dis
        self.max_range = max_range
        self.angle_increment = self.fov / (self.num_beams - 1)
        self.theta_index_increment = theta_dis * self.angle_increment / (2. * np.pi)
        self.orig_c = None
        self.orig_s = None
        self.orig_x = None
        self.orig_y = None
        self.map_height = None
        self.map_width = None
        self.map_resolution = None
        # self.dt = None

        # precomputing corresponding cosines and sines of the angle array
        theta_arr = np.linspace(0.0, 2 * np.pi, num=theta_dis)
        self.sines = np.sin(theta_arr).astype(np.float32)
        self.cosines = np.cos(theta_arr).astype(np.float32)

    def set_map(self, map_path, map_ext):
        """ Set the bitmap of the scan simulator by path.

        Args:
            map_path (str): path to the map yaml file
            map_ext (str): extension (image type) of the map image

        Returns:
            flag (bool): if image reading and loading is successful
        """

        # load map image
        map_img_path = os.path.splitext(map_path)[0] + map_ext

        self.map_img = np.array(Image.open(map_img_path).transpose(Image.FLIP_TOP_BOTTOM))
        self.map_img = self.map_img.astype(np.float64)

        if self.map_img.max() == 1.:
            self.map_img *= 255.

        # grayscale -> binary
        self.map_img[self.map_img <= 128.] = 0.
        self.map_img[self.map_img > 128.] = 255.

        self.map_height = self.map_img.shape[0]
        self.map_width = self.map_img.shape[1]

        # load map yaml
        with open(map_path, 'r') as yaml_stream:
            try:
                map_metadata = yaml.safe_load(yaml_stream)
                self.map_resolution = np.array(map_metadata['resolution'], dtype=np.float32)
                self.origin = np.array(map_metadata['origin'], dtype=np.float32)
            except yaml.YAMLError as ex:
                print(ex)

        # calculate map parameters
        self.orig_x = np.array(self.origin[0], dtype=np.float32)
        self.orig_y = np.array(self.origin[1], dtype=np.float32)
        self.orig_s = np.array(np.sin(self.origin[2]), dtype=np.float32)
        self.orig_c = np.array(np.cos(self.origin[2]), dtype=np.float32)

        # get the distance transform
        # if os.path.exists(os.path.splitext(map_path)[0] + '_dt.npy'):
        #     self.dt = np.load(os.path.splitext(map_path)[0] + '_dt.npy')
        # else:
        #     print('Calculating distance transform...')
        #     self.dt = get_dt(self.map_img, self.map_resolution)
        #     np.save(os.path.splitext(map_path)[0] + '_dt.npy', self.dt)
        #
        # self.dt = self.dt.astype(np.float32)

        self.occupancy_grid = self.map_img.astype(np.uint8)  # 0 = obstacle, 255 = free
        self.occupancy_grid[self.occupancy_grid > 0] = 1  # make it binary (0 or 1)

        return True

    def scan(self, pose):
        """Perform simulated 2D scan by pose on the given map.

        Args:
            pose (np.ndarray(3, )): current pose of the scan frame in the map

        Returns:
            scan (np.ndarray(num_beams, )): resulting laser scan at the pose
        """

        # scan = get_scan(pose, self.theta_dis, self.fov, self.num_beams, self.theta_index_increment, self.sines,
        #                 self.cosines, self.eps, self.orig_x, self.orig_y, self.orig_c, self.orig_s, self.map_height,
        #                 self.map_width, self.map_resolution, self.dt, self.max_range)
        scan = get_scan(
            pose, self.theta_dis, self.fov, self.num_beams, self.theta_index_increment,
            self.sines, self.cosines,
            self.orig_x, self.orig_y, self.map_height, self.map_width,
            self.map_resolution, self.occupancy_grid, self.max_range
        )

        return scan

    def get_increment(self):
        return self.angle_increment
