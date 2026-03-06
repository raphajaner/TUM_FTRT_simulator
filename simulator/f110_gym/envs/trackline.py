from copy import deepcopy
import numpy as np
from numba import njit
import os
from PIL import Image
import yaml
from scipy.ndimage import distance_transform_edt as edt
from f110_gym.envs.track.cubic_spline import CubicSpline2D


class CircularQueue:
    def __init__(self, size):
        self.size = size
        self.queue = np.ones(size)
        self.pointer = 0

    def add(self, element):
        self.queue[self.pointer] = element
        self.pointer = (self.pointer + 1) % self.size

    def mean(self):
        return np.mean(self.queue)

    def max(self):
        return np.max(self.queue)


class Map:
    def __init__(self, map_path, map_ext):
        map_img_path = os.path.splitext(map_path)[0] + map_ext
        self.map_img = np.array(Image.open(map_img_path).transpose(Image.FLIP_TOP_BOTTOM)).astype(np.float64)
        self.map_img[self.map_img <= 128.] = 0.
        self.map_img[self.map_img > 128.] = 255.
        self.map_height = self.map_img.shape[0]
        self.map_width = self.map_img.shape[1]
        # load map yaml
        with open(map_path + '.yaml', 'r') as yaml_stream:
            try:
                map_metadata = yaml.safe_load(yaml_stream)
                self.map_resolution = map_metadata['resolution']
                self.origin = map_metadata['origin']
            except yaml.YAMLError as ex:
                print(ex)

        self.orig_x = self.origin[0]
        self.orig_y = self.origin[1]
        self.orig_s = np.sin(self.origin[2])
        self.orig_c = np.cos(self.origin[2])

        self.map_metainfo = (
            self.orig_x, self.orig_y, self.orig_c, self.orig_s, self.map_height, self.map_width,
            self.map_resolution)


@njit
def get_trackline_segment(path, point):
    # replace without using norm function
    dists = np.sqrt((point[0] - path[:, 0]) ** 2 + (point[1] - path[:, 1]) ** 2)
    min_dist_segment = np.argmin(dists)
    if min_dist_segment == 0:
        return 0, dists
    elif min_dist_segment == len(dists) - 1:
        return len(dists) - 2, dists

    if dists[min_dist_segment + 1] < dists[min_dist_segment - 1]:
        return min_dist_segment, dists
    else:
        return min_dist_segment - 1, dists


def interp_pts(ss, idx, dists):
    """
    Returns the distance along the trackline and the height above the trackline
    Finds the reflected distance along the line joining wpt1 and wpt2
    Uses Herons formula for the area of a triangle

    """
    d_ss = ss[idx + 1] - ss[idx]
    d1, d2 = dists[idx], dists[idx + 1]

    if d1 < 0.01:  # at the first point
        x = 0
        h = 0
    elif d2 < 0.01:  # at the second point
        x = dists[idx]  # the distance to the previous point
        h = 0  # there is no distance
    else:
        # if the point is somewhere along the line
        s = (d_ss + d1 + d2) / 2
        Area_square = (s * (s - d1) * (s - d2) * (s - d_ss))
        Area = Area_square ** 0.5
        h = Area * 2 / d_ss
        if np.isnan(h):
            h = 0
        x = (d1 ** 2 - h ** 2) ** 0.5

    return x, h


class TrackLine:
    # Taken from https://github.com/BDEvan5/F1TenthRacingDRL/blob/master/F1TenthRacingDRL/Planners/TrackLine.py#L208

    def __init__(self, map_paths, config_map, filename, wpt_xind, wpt_yind, flip_driving_direction=False):
        self.config_map = config_map
        self.map_paths = map_paths

        self.wpt_xind = wpt_xind
        self.wpt_yind = wpt_yind

        self.path = None
        self.theta = None
        self.velocity = None
        self.kappa = None
        self.s_track = None
        self.ss = None

        track = np.loadtxt(filename, delimiter=self.config_map.wpt_delim, skiprows=self.config_map.wpt_rowskip)

        if flip_driving_direction:
            track = track[::-1, :]

        self.path = track[:, [self.wpt_xind, self.wpt_yind]]

        cubic_spline = CubicSpline2D(track[:, self.wpt_xind], track[:, self.wpt_yind])


        # TODO: Check if this is correct
        # self.theta = track[:, self.config_map.wpt_thind]
        self.theta = np.array([cubic_spline.calc_yaw(s) for s in cubic_spline.s])[:len(self.path)]

        # Ensure continuity and alignment with the track direction
        # calculate direction from position difference
        diffs = self.path[1:, :] - self.path[:-1, :]
        headings = np.arctan2(diffs[:, 1], diffs[:, 0])
        headings = np.concatenate([headings, [headings[-1]]])
        headings = np.unwrap(headings)

        # Fix 180-degree flips: if theta opposes heading, flip it by pi
        angle_diff = np.arctan2(np.sin(self.theta - headings), np.cos(self.theta - headings))
        self.theta[np.abs(angle_diff) > np.pi / 2] += np.pi

        # align theta with headings (remove multiples of 2pi)
        self.theta = self.theta - 2 * np.pi * np.round((self.theta - headings) / (2 * np.pi))

        # self.kappa = track[:, self.config_map.wpt_kappa]
        # self.s_track = track[:, 0]

        self.kappa = np.array([cubic_spline.calc_curvature(s) for s in cubic_spline.s])[:len(self.path)]
        self.s_track = cubic_spline.s[:len(self.path)]

        try:
            self.velocity = track[:, self.config_map.wpt_vind]
        except:
            self.velocity = np.zeros_like(self.path[:, 0])
            # print("Warning: Velocity not found in track data, using zeros.")

        # self.velocity = np.zeros_like(self.path[:, 0])

        seg_lengths = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.ss = np.insert(np.cumsum(seg_lengths), 0, 0)

        self.total_s = self.ss[-1]
        self.N = len(self.path)

        self.diffs = self.path[1:, :] - self.path[:-1, :]
        self.l2s = self.diffs[:, 0] ** 2 + self.diffs[:, 1] ** 2

        self.max_distance = 0
        self.distance_allowance = 1

        # map itself
        self.map = Map(map_paths, map_ext=config_map.map_ext)

    @property
    def waypoints(self):
        # x, y, theta, kappa, v

        return deepcopy(np.vstack((self.path[:, 0], self.path[:, 1], self.theta, self.kappa, self.velocity)).T)

    def calculate_progress(self, point):
        idx, dists = self.get_trackline_segment(point)

        x, h = self.interp_pts(idx, dists)

        s = self.ss[idx] + x

        return s

    def calculate_progress_percent(self, point):
        s = self.calculate_progress(point)
        s_percent = s / self.total_s

        return s_percent

    def interp_pts(self, idx, dists):
        """
        Returns the distance along the trackline and the height above the trackline
        Finds the reflected distance along the line joining wpt1 and wpt2
        Uses Herons formula for the area of a triangle

        """
        return interp_pts(self.ss, idx, dists)

    def get_trackline_segment(self, point):
        return get_trackline_segment(self.path, point)

    def plot(self):
        # plot the line on the map image
        import matplotlib.pyplot as plt
        plt.imshow(self.map.map_img, cmap='gray',
                   extent=(self.map.orig_x, self.map.orig_x + self.map.map_width * self.map.map_resolution,
                           self.map.orig_y, self.map.orig_y + self.map.map_height * self.map.map_resolution))
        plt.plot(self.path[:, 0], self.path[:, 1], 'r-', linewidth=2)
        plt.scatter(self.path[:, 0], self.path[:, 1], c='b', s=1)
        plt.title('Track Line')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.axis('equal')
        plt.show()


class RacingLine(TrackLine):
    def __init__(self, map_name, map_paths, config_map, flip_driving_direction=False):
        filename = config_map.map_path + f'{map_name}/{map_name}_raceline.csv'
        # format of the loaded file is:
        # s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2
        wpt_xind = 1
        wpt_yind = 2
        super().__init__(map_paths, config_map, filename, wpt_xind, wpt_yind, flip_driving_direction)


class CenterLine(TrackLine):
    def __init__(self, map_name, map_paths, config_map, flip_driving_direction=False):
        filename = config_map.map_path + f'{map_name}/{map_name}_centerline.csv'
        # format of the loaded file is:
        # x_m;y_m;w_tr_right_m;w_tr_left_m
        wpt_xind = 0
        wpt_yind = 1
        super().__init__(map_paths, config_map, filename, wpt_xind, wpt_yind, flip_driving_direction)
