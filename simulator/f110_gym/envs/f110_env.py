import logging
from copy import deepcopy
import gymnasium as gym
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

from f110_gym.envs.base_classes import Simulator, Integrator
from f110_gym.envs.trackline import RacingLine, CenterLine, CircularQueue
from f110_gym.envs.env_utils import nearest_point_on_trajectory
from f110_gym.envs.laser_models import ScanSimulator2D

WINDOW_W = 800
WINDOW_H = 800


class F110Env(gym.Env):
    """OpenAI gym environment for F1TENTH. Should be initialized by calling gym.make('f110_gym:f110-v1', **kwargs)."""

    metadata = {'render_modes': ['human', 'human_fast'], 'render_fps': 100}

    def __init__(self, config, map_names, seed=42, render_mode=None, eval_mode=False):
        self.config = config
        self.eval_mode = eval_mode

        # Setting noise parameters
        self.add_noise_lidar = config.sim.add_noise_lidar
        self.add_noise_yaw_rate = config.sim.add_noise_yaw_rate
        self.add_noise_vel_x = config.sim.add_noise_vel_x

        # Domain randomization
        self.domain_randomize_mu = config.sim.domain_randomize_mu
        self.domain_randomize_dt = config.sim.domain_randomize_dt
        self.domain_randomize_actions = config.sim.domain_randomize_actions

        self.flip_driving_direction = self.config.sim.flip_driving_direction
        self.driving_direction = False

        # Vehicle settings
        self.params = self.config.sim.vehicle_params

        self.num_agents = self.config.sim.n_agents
        self.timestep = self.config.sim.dt
        # self.lidar_noise = self.config.sim.lidar_noise
        self.ego_idx = 0
        self.static_opponent = False

        # Map and center lines
        self.map_name = map_names[0]
        self.map_path = self.config.maps.map_path + f'{self.map_name}/{self.map_name}'
        self.map_ext = self.config.maps.map_ext

        # Scan simulator
        self.n_lidar_beams = self.params.lidar.points
        self.lidar_fov = np.deg2rad(self.params.lidar.fov_deg)

        #  Hokuyo UST-10LX used on the F1TENTH cars, has max range of 10m!
        self.scan_simulator = ScanSimulator2D(
            self.n_lidar_beams,
            self.lidar_fov,
            max_range=self.params['lidar']['max_range']
        )
        self.scan_simulator.set_map(self.map_path + '.yaml', self.map_ext)

        # Center and racing lines
        self.center_line = CenterLine(self.map_name, self.map_path, config_map=self.config.maps,
                                      flip_driving_direction=False)

        self.racing_line = RacingLine(self.map_name, self.map_path, config_map=self.config.maps,
                                      flip_driving_direction=False)

        self.start_position_line = self.racing_line if self.config.sim.start_positions.line_type == 'race' else self.center_line

        self.start_pose_mode = self.config.sim.start_pose_mode
        self.start_pose_idx = -1
        self.start_positions_n_clusters = self.config.sim.start_positions.n_clusters
        self.start_pose = self._get_start_positions()
        self.n_positions = self.start_pose.shape[0]
        self.n_split = self.config.sim.start_positions.n_split
        if self.n_split is None:
            self.n_split = self.n_positions // self.num_agents

        # Rendering
        self.renderer = None
        self._render_mode = None
        self.render_mode = render_mode
        self.render_callbacks = []

        # Simulator
        # create seed from the current time
        self.seed = seed
        self.np_random = np.random.default_rng(seed=self.seed)
        self.dynamic_model = Integrator.Pacejka
        self.sim = Simulator(
            self.params,
            self.num_agents,
            self.seed,
            self.scan_simulator,
            self.timestep,
            integrator=self.dynamic_model,
            soft_collisions=self.config.sim.allow_soft_collision,
            num_beams=self.n_lidar_beams,
            fov=self.lidar_fov,
            add_noise_lidar=self.add_noise_lidar,
            add_noise_yaw_rate=self.add_noise_yaw_rate,
            add_noise_vel_x=self.add_noise_vel_x,
        )
        self.sim.set_map(self.map_path + '.yaml', self.map_ext)
        self.n_laps = self.config.sim.n_laps

        # Reward params (use only non-zero values)
        self.reward_params = {key: value for key, value in self.config.sim.reward.items() if value != 0.0}

        # States
        self.prev_obs = None
        self.prev_progress = None
        self.near_starts = None
        self.toggle_list = None
        self.start_xs = None
        self.start_ys = None
        self.start_thetas = None
        self.start_rot = None

        # Others
        self.control_to_sim_ratio = int(self.config.sim['controller_dt'] / self.config.sim['dt'])
        assert self.control_to_sim_ratio >= 1, "Controller dt must be greater than or equal to sim dt"

        self.overtaking_matrix = np.zeros((self.num_agents, self.num_agents), dtype=bool)

        # Race info
        self.lap_times = None
        self.lap_counts = None
        self.current_time = None
        self.progress_queue = None
        self.initial_lap_progress = None

        # Action space
        self.action_space = gym.spaces.Box(
            low=np.array([self.params['s_min'], self.params['v_min']]),
            high=np.array([self.params['s_max'], self.params['v_max']]),
            shape=(2,), dtype=np.float64
        )

        # Observation space
        self.observation_space = gym.spaces.Dict(
            {
                # Dynamic states:[x, y, steer_angle, vel, yaw_angle, yaw_rate, slip_angle]
                'pose_x': gym.spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'pose_y': gym.spaces.Box(
                    low=-np.inf, high=np.inf,
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'steering_angle': gym.spaces.Box(
                    low=self.params['s_min'], high=self.params['s_max'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'speed': gym.spaces.Box(
                    low=self.params['v_min'], high=self.params['v_max'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'pose_psi': gym.spaces.Box(
                    low=-2 * np.pi, high=2 * np.pi,
                    shape=(self.num_agents,), dtype=np.float64),
                'yaw_rate': gym.spaces.Box(
                    low=-self.params['physical_limits']['yaw_rate'], high=self.params['physical_limits']['yaw_rate'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'slip_angle': gym.spaces.Box(
                    low=-self.params['physical_limits']['acc_y'], high=self.params['physical_limits']['acc_y'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                # Scan
                'lidar_scan': gym.spaces.Box(
                    low=0, high=self.params['lidar']['max_range'],
                    shape=(self.num_agents, self.n_lidar_beams), dtype=np.float32
                ),
                'lidar_scan_orig': gym.spaces.Box(
                    low=0, high=self.params['lidar']['max_range'],
                    shape=(self.num_agents, self.n_lidar_beams), dtype=np.float32
                ),
                'lidar_scan_min': gym.spaces.Box(
                    low=0, high=self.params['lidar']['max_range'],
                    shape=(self.num_agents,), dtype=np.float32
                ),
                # Additional dynamic states
                'vel_x': gym.spaces.Box(
                    low=self.params['v_min'], high=self.params['v_max'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'vel_y': gym.spaces.Box(
                    low=self.params['v_min'], high=self.params['v_max'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'acc_x': gym.spaces.Box(
                    low=-self.params['a_max'], high=self.params['a_max'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                'acc_y': gym.spaces.Box(
                    low=-self.params['physical_limits']['acc_y'], high=self.params['physical_limits']['acc_y'],
                    shape=(self.num_agents,), dtype=np.float64
                ),
                # Previous action
                'prev_action': gym.spaces.Box(
                    low=np.repeat([[self.params['s_min'], self.params['v_min']]], self.num_agents, axis=0),
                    high=np.repeat([[self.params['s_max'], self.params['v_max']]], self.num_agents, axis=0),
                    shape=(self.num_agents, 2),
                    dtype=np.float64
                ),
                # Collision checks
                'collisions': gym.spaces.Box(low=0, high=1, shape=(self.num_agents,), dtype=bool),
                'collisions_env': gym.spaces.Box(low=0, high=1, shape=(self.num_agents,), dtype=bool),
                'collisions_overtaking_agents': gym.spaces.Box(low=0, high=1, shape=(self.num_agents,), dtype=bool),
                'collisions_overtaking_env': gym.spaces.Box(low=0, high=1, shape=(self.num_agents,), dtype=bool),
                # Overtaking success
                'overtaking_success': gym.spaces.Box(low=0, high=1, shape=(1,), dtype=bool),
                'close_opponent': gym.spaces.Box(low=-20.0, high=20.0, shape=(1, 3), dtype=np.float64),
                # Lap info
                'lap_times': gym.spaces.Box(low=0, high=np.inf, shape=(self.num_agents,), dtype=np.float64),
                'lap_counts': gym.spaces.Box(low=0, high=np.inf, shape=(self.num_agents,), dtype=np.int8),
                # Others
                'progress': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float64),
                'safe_velocity': gym.spaces.Box(low=0.0, high=self.params['v_max'], shape=(1,), dtype=np.float64),
                'max_velocity': gym.spaces.Box(low=0.0, high=self.params['v_max'] + 2, shape=(1,), dtype=np.float64),
            }
        )

    @property
    def render_mode(self):
        """Get the rendering mode."""
        return self._render_mode

    @render_mode.setter
    def render_mode(self, render_mode):
        """Set the rendering mode."""
        if render_mode in ['human', 'human_fast']:
            self._render_mode = render_mode
            if self.renderer is None:
                # Import here to avoid import on non-gui systems
                from f110_gym.envs.rendering import EnvRenderer
                from pyglet import options as pygl_options
                pygl_options['debug_gl'] = False
                self.renderer = EnvRenderer(WINDOW_W, WINDOW_H)
                self.renderer.update_map(self.map_path, self.map_ext, self.map_name, self.racing_line.waypoints)
        else:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None

    def step(self, action):
        """ Step function for the gym env."""
        if len(action.shape) < 2:
            action = np.expand_dims(action, 0)

        if self.domain_randomize_actions:
            # randomize the action by adding noise to the action up to 5 percent of the action
            rel_noise = self.np_random.uniform(-0.2, 0.2, size=action.shape)
            action = np.clip(action * (1 + rel_noise), self.action_space.low, self.action_space.high)

        for _ in range(self.control_to_sim_ratio):

            if self.static_opponent and self.current_time > 5.0:
                # If the opponent is idle, set the action to zero
                for i in range(1, self.num_agents):
                    action[i] = np.array([0.0, 0.0], dtype=np.float64)

            obs = self.sim.step(action)

            self.current_time = self.current_time + self.timestep

            # Reset opponent if it collides with the environment
            for idx in np.where(obs['collisions'])[0]:
                if obs['collisions'][idx]:
                    if idx == self.ego_idx and not self.eval_mode:
                        pass
                    else:
                        _, _, _, min_dist_segment = nearest_point_on_trajectory(self.sim.agent_poses[idx][:2],
                                                                                self.center_line.waypoints[:, :2])

                        if idx == self.ego_idx:
                            # penalty for collision is +5s on the lap time
                            self.current_time += 5.0
                            self.progress_queue = CircularQueue(20)
                            # print(f'penalty for collision: +5s on the lap time, current time: {self.current_time:.2f}s')
                        else:
                            # Reset the ego vehicle to the nearest segment on the center line
                            min_dist_segment = (min_dist_segment + len(self.center_line.waypoints) // 10) % len(
                                self.center_line.waypoints)

                        self.sim.agents[idx].reset(self.center_line.waypoints[min_dist_segment])

            if obs['collisions'][self.ego_idx]:
                break

        # Calculate lap progress for all vehicles
        lap_progress_all = []
        for i in range(self.num_agents):
            lap_progress = self.center_line.calculate_progress(
                np.array([self.sim.agent_poses[i][0], self.sim.agent_poses[i][1]]))
            lap_progress_all.append(lap_progress % self.center_line.total_s)  # Normalize within track length

        # use the lap progress queue to define that we are done with one lap when in the step before the lap progress was smaller than the initial lap progress and now it is larger than the initial lap progress
        lap_done = np.array([False] * self.num_agents)
        for i in range(self.num_agents):
            if i == 0 and self.prev_progress < self.initial_lap_progress <= lap_progress_all[i]:
                self.lap_counts[i] += 1
                # print(f'Ego vehicle completed lap {self.lap_counts[i]} at time {self.current_time:.2f}s')
                # do n_laps until the agent is done
                if self.lap_counts[i] >= self.n_laps:
                    # Mark the lap as done for this agent
                    lap_done[i] = True
            self.lap_times[i] = self.current_time

        # Initialize overtaking success tracking
        overtaking_success = np.array([False] * self.num_agents)

        # Iterate over vehicle pairs to check for overtaking opportunities
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i == j:
                    continue

                # Original progress values
                progress_i = lap_progress_all[i]
                progress_j = lap_progress_all[j]
                track_length = self.center_line.total_s

                boundary_threshold = 2.0  # This can be adjusted based on vehicle speed or track properties

                # Adjust progress values for lap boundaries if vehicles are near the start or end of the lap
                if abs(progress_i - progress_j) > track_length - boundary_threshold:
                    # If vehicles are close to the lap boundary but on opposite ends, adjust one temporarily
                    if progress_i < boundary_threshold:
                        # Vehicle i is near the start, so shift its progress forward to compare correctly
                        progress_i += track_length
                    elif progress_j < boundary_threshold:
                        # Vehicle j is near the start, so shift its progress forward to compare correctly
                        progress_j += track_length

                # Calculate forward and backward differences with adjusted progress values
                forward_diff = (progress_j - progress_i) % track_length
                backward_diff = (progress_i - progress_j) % track_length

                # Determine if vehicle i is behind vehicle j (considering proximity to start overtaking)
                if forward_diff < backward_diff:  # Vehicle i is effectively behind vehicle j
                    # Start overtaking if close enough and not already overtaken by the other vehicle
                    if 0 < forward_diff < 3.0 and not self.overtaking_matrix[j, i]:
                        if not self.overtaking_matrix[i, j]:
                            # print(f'Vehicle {i} started overtaking vehicle {j}')
                            if self.config.env.drs_gain > 0.0:
                                self.sim.agents[i].v_max = self.params['v_max'] + self.config.env.drs_gain
                        self.overtaking_matrix[i, j] = 1

                    elif self.overtaking_matrix[i, j] == 1 and forward_diff > 5.0:
                        # Abort overtaking if distance has increased significantly
                        self.overtaking_matrix[i, j] = 0
                        if self.config.env.drs_gain > 0.0:
                            self.sim.agents[i].v_max = self.params['v_max']
                        # print(f'Vehicle {i} aborted overtaking vehicle {j}')

                # Check if vehicle i is in front and complete the overtaking if within the right distance range
                elif self.overtaking_matrix[i, j] == 1 and 1.5 < backward_diff < 10.0:
                    self.overtaking_matrix[i, j] = 0
                    overtaking_success[i] = True
                    if self.config.env.drs_gain > 0.0:
                        self.sim.agents[i].v_max = self.params['v_max']
                    # print(f'Vehicle {i} has overtaken vehicle {j}')

        obs['overtaking_success'] = np.array([overtaking_success[0]], dtype=bool)
        obs['lap_times'] = self.lap_times
        obs['lap_counts'] = self.lap_counts
        obs['prev_action'] = action
        obs['max_velocity'] = np.array([self.sim.agents[i].v_max for i in range(self.num_agents)], dtype=np.float64)

        # Lap progress
        current_progress = lap_progress_all[self.ego_idx]
        progress = np.clip(current_progress - self.prev_progress, 0.0, 1.0)
        if np.isnan(progress):
            progress = 0.0
            logging.warning('Progress is NaN, resetting to 0.0')
        obs['progress'] = np.array([progress], dtype=np.float64)
        self.prev_progress = deepcopy(current_progress)

        # Check that ego vehicle did make progress over the last 100 steps or count as a collision
        self.progress_queue.add(progress)
        if self.progress_queue.max() <= 0.005:
            if self.eval_mode:
                # reset the ego vehicle to the center line and give time penalty
                _, _, _, min_dist_segment = nearest_point_on_trajectory(self.sim.agent_poses[0][:2],
                                                                        self.center_line.waypoints[:, :2])
                self.sim.agents[0].reset(self.center_line.waypoints[min_dist_segment])
                # clear the progress queue
                self.progress_queue = CircularQueue(20)
                self.lap_times += 5.0  # add 5 seconds to the lap time
            else:
                obs['collisions'][self.ego_idx] = True
            # # print(f'Ego vehicle did not make progress over the last 100 steps: {self.progress_queue.max()}')
            # if self.sim.overtaking_idx[self.sim.close_opponent_idx]:
            #     obs['collisions_overtaking_env'][self.ego_idx] = True
            # else:
            #     obs['collisions_env'][self.ego_idx] = True

        # check if ego exceeds physical limits and count as collision
        # for key in self.params['physical_limits'].keys():
        #     if key in obs and np.any(np.abs(obs[key]) > self.params['physical_limits'][key]):
        #
        #
        #         print(f'Ego vehicle exceeded physical limits: {key} with values {obs[key]}')
        #         # clip the values to the physical limits
        #         # obs[key] = np.clip(obs[key], -self.params['physical_limits'][key], self.params['physical_limits'][key])
        #         obs['collisions'][self.ego_idx] = True
        #         if self.sim.overtaking_idx[self.sim.close_opponent_idx]:
        #             obs['collisions_overtaking_env'][self.ego_idx] = True
        #         else:
        #             obs['collisions_env'][self.ego_idx] = True

        # clip all the values in the observation to the observation space
        # for key in obs.keys():
        #     if self.observation_space[key].is_bounded() and self.observation_space[key].dtype != bool:
        #         obs[key] = np.clip(obs[key], self.observation_space[key].low, self.observation_space[key].high)
        #         print(f'bounded {key}')

        # Check if the episode is done when ego vehicle has completed 2 laps or has collided

        truncated = lap_done[self.ego_idx]

        if self.eval_mode:
            timeout = True if self.lap_times[0] > 300 else False
            terminated = timeout
        else:
            # Termination conditions for training mode
            terminated = obs['collisions'][self.ego_idx]

        # Check if overtaking was successful
        if overtaking_success[0]:
            obs['overtaking_success'][0] = True

            # Dynamic reset of the overtaken agent for efficient training
            if self.config.sim.start_positions.dynamic_reset:
                self._dynamic_opponent_reset(obs)

        # Reward
        reward, reward_info = self.calc_reward(obs, self.prev_obs)

        assert obs['lap_times'][0] != self.prev_obs['lap_times'][0]

        self.prev_obs = deepcopy(obs)  # Deepcopy to avoid reference issues, do not touch!

        if self.render_mode == "human" or self.render_mode == "human_fast":
            self.render()

        # plot the lidar scan as a line
        # plt.clf()
        # plt.plot(obs['lidar_scan'][0], label='lidar scan')
        # plt.ylim(-10, 10)
        # plt.title('Lidar scan')
        # plt.xlabel('x')
        # plt.ylabel('y')
        # plt.legend()
        # plt.pause(0.001)
        # print yaw rate
        # print if there was a collision

        # obs['lidar_scan'] = obs['lidar_scan'].astype(np.float16)

        return obs, reward, terminated, truncated, deepcopy(reward_info)

    def reset(self, options=None, seed=None, map_name=None):
        """Reset the environment."""

        if self.flip_driving_direction is not None and self.np_random.uniform(0, 1) < self.flip_driving_direction:
            # print('Flipping driving direction!')
            # Flip the driving direction by inverting the previous driving direction
            self.driving_direction = not self.driving_direction
            self.center_line = CenterLine(self.map_name, self.map_path, config_map=self.config.maps,
                                          flip_driving_direction=self.driving_direction)
            self.racing_line = RacingLine(self.map_name, self.map_path, config_map=self.config.maps,
                                          flip_driving_direction=self.driving_direction)
            self.start_position_line = self.center_line
            self.start_pose = self._get_start_positions()

        self.static_opponent = False  # if (self.np_random.uniform(0, 1) < 0.8 or self.eval_mode) else True

        # Reset the start positions
        if self.start_pose_mode == 'first':
            pass
        elif self.start_pose_mode == 'min_curve':
            self.start_pose_idx = np.argmin(np.abs(self.start_pose[:, 3]))
        elif self.start_pose_mode == 'sequential':
            self.start_pose_idx += 1
        elif self.start_pose_mode == 'random':
            self.start_pose_idx = self.np_random.integers(0, self.n_positions)
        else:
            raise ValueError(f'Unknown start_pose_mode: {self.start_pose_mode}')

        idx_range = self.start_pose_idx + np.arange(0, self.num_agents * self.n_split, self.n_split)

        if self.config.sim.start_positions.dynamic_reset and len(idx_range) > 2:
            idx_range[-1] = self.start_pose_idx - self.n_split
        idx_range %= self.n_positions

        poses = self.start_pose[idx_range]

        # Initialize attributes
        self.current_time = 0.0
        self.near_starts = np.array([True] * self.num_agents)
        self.toggle_list = np.zeros((self.num_agents,))

        # states after reset
        self.start_xs = poses[:, 0]
        self.start_ys = poses[:, 1]
        self.start_thetas = poses[:, 2]

        self.start_rot = np.array(
            [[np.cos(-self.start_thetas[0]), -np.sin(-self.start_thetas[0])],
             [np.sin(-self.start_thetas[0]), np.cos(-self.start_thetas[0])]]
        )

        self.lap_times = np.zeros((self.num_agents,))
        self.lap_counts = np.zeros((self.num_agents,), dtype=np.int8)

        # Reset the simulator and correct observations
        obs = self.sim.reset(poses)

        obs['lap_times'] = self.lap_times
        obs['lap_counts'] = self.lap_counts
        obs['prev_action'] = np.zeros((self.num_agents, 2))
        obs['progress'] = np.array([0.0], dtype=np.float64)
        obs['overtaking_success'] = np.array([False], dtype=bool)
        obs['max_velocity'] = np.array([self.sim.agents[i].v_max for i in range(self.num_agents)], dtype=np.float64)

        self.overtaking_matrix = self.overtaking_matrix * 0

        self.prev_progress = self.center_line.calculate_progress(
            np.array([obs['pose_x'][0], obs['pose_y'][0]])) % self.center_line.total_s

        self.initial_lap_progress = self.prev_progress
        # print(f'Initial lap progress: {self.initial_lap_progress}')
        self.progress_queue = CircularQueue(20)

        self.prev_obs = deepcopy(obs)
        _, reward_info = self.calc_reward(obs, obs)

        # Set all entries in the reward_info to 0
        info = {key: 0.0 for key in reward_info.keys()}

        if self.render_mode == "human" or self.render_mode == "human_fast":
            self.render()

        if self.domain_randomize_mu:
            # Randomize the friction coefficient
            mu = self.params['mu'] * (self.np_random.uniform(-0.05, 0.05) + 1)
            # print(f'Randomized friction coefficient mu: {mu:.3f}')
            for agent in self.sim.agents:
                agent.set_mu(mu)

        if self.domain_randomize_dt:
            # Randomize the dt
            dt = self.timestep + np.clip(self.np_random.normal(0, 0.001), -0.0025, 0.0025)
            for agent in self.sim.agents:
                agent.set_dt(dt)

        return obs, info

    def render(self):
        """Render the environment."""
        if self.renderer is not None:
            self.renderer.update_obs(self.prev_obs)
            for render_callback in self.render_callbacks:
                render_callback(self.renderer)
            self.renderer.dispatch_events()
            self.renderer.on_draw()
            self.renderer.flip()
            if self.render_mode == 'human':
                time.sleep(0.005)
            elif self.render_mode == 'human_fast':
                pass

    def close(self):
        """Close the environment."""
        if self.renderer is not None:
            self.renderer.close()
        self.renderer = None
        super().close()

    def calc_reward(self, obs, prev_obs):
        """Calculate the reward for the current step."""

        return self._calc_reward(self.reward_params, obs, prev_obs, self.timestep * self.control_to_sim_ratio,
                                 self.action_space)

    @staticmethod
    def _calc_reward(reward_params, obs, prev_obs, timestep, action_space):

        # reward_info = {'reward_' + key: 0.0 for key in reward_params.keys()}
        # reward_info['reward'] = 0.0
        reward_info = {}
        i = 0  # Assuming single agent for now, can be extended for multiple agents
        for key, reward_param in reward_params.items():
            if key in 'safe_distance_to_obstacles':
                distance = obs['lidar_scan_min'][i]
                distance_threshold = 0.25
                if distance < distance_threshold:
                    reward_info['reward_' + key] = (distance_threshold - distance) * reward_param
                    # print(f'safe_distance_to_obstacles reward: {reward_info["reward_" + key]:.4f}')
                else:
                    reward_info['reward_' + key] = 0.0

            elif key in 'progress':
                reward_info['reward_' + key] = obs['progress'][i] * reward_param

            elif key in 'traveled_distance':
                reward_info['reward_' + key] = obs['vel_x'][i] * timestep * reward_param

            elif key in 'collision':
                reward_info['reward_' + key] = obs['collisions'][i] * reward_param

            elif key in 'long_vel':
                reward_info['reward_' + key] = obs['vel_x'][i] * reward_param

            elif key in 'lat_vel':
                reward_info['reward_' + key] = obs['vel_y'][i] * reward_param

            elif key in 'lat_acc':
                reward_info['reward_' + key] = np.abs(obs['acc_y'][i]) * reward_param

            elif key in 'action_change':
                # reward_info['reward_' + key] = np.sum(np.abs(obs['prev_action'][i] - prev_obs['prev_action'][i]) / (
                #         action_space.high - action_space.low)) * reward_param
                reward_info['reward_' + key] = np.linalg.norm((obs['prev_action'][i] - prev_obs['prev_action'][i]) / (
                        action_space.high - action_space.low)) * reward_param

            elif key in 'steering_change':
                reward_info['reward_' + key] = np.linalg.norm(
                    obs['prev_action'][i][0] - prev_obs['prev_action'][i][0]) / (
                                                       (action_space.high[0] - action_space.low[0]) / 2) * reward_param

            elif key in 'yaw_change':
                reward_info['reward_' + key] = np.abs(obs['yaw_rate'][i] - prev_obs['yaw_rate'][i]) * reward_param

            elif key in 'overtaking':
                reward_info['reward_' + key] = reward_param if obs['overtaking_success'][i] else 0.0

            elif key in 'low_speed_penalty':
                reward_info['reward_' + key] = reward_param if obs['speed'][i] < 0.5 else 0.0

            else:
                raise ValueError(f'Unknown reward key: {key}')

        # Total reward
        reward = sum(reward_info.values())
        reward_info['reward'] = reward

        # reward_info = {'reward': reward}

        return reward, reward_info

    def _get_start_positions(self):
        """Get the start positions for the vehicles."""

        # Kappa threshold to avoid sharp start positions in sharp turns
        # select_idx = np.abs(self.start_position_line.waypoints[:, 3]) < self.config.sim.start_positions.kappa_threshold
        select_idx = np.ones(len(self.start_position_line.waypoints), dtype=bool)

        waypoints = self.start_position_line.waypoints[select_idx]
        ss = self.start_position_line.ss[select_idx]

        # Find the start positions using kmeans
        cluster_points = np.stack((waypoints[:, 0], waypoints[:, 1], ss), axis=1)
        kmeans = KMeans(n_clusters=self.start_positions_n_clusters, random_state=0, n_init='auto').fit(
            cluster_points)

        # Get one waypoint from each cluster that is closest to the cluster center
        start_poses = np.zeros((self.start_positions_n_clusters, 5))
        track_ss = np.zeros((self.start_positions_n_clusters,))

        for i in range(self.start_positions_n_clusters):
            dists = np.linalg.norm(waypoints[kmeans.labels_ == i, :2] - kmeans.cluster_centers_[i, :2], axis=1)
            idx = np.argmin(dists)
            track_ss[i] = ss[kmeans.labels_ == i][idx]
            start_poses[i] = waypoints[kmeans.labels_ == i, :][idx]

        # reorder the poses again so that they are in order of the track
        start_poses = start_poses[track_ss.argsort()]

        do_plot = False
        if do_plot:
            plt.figure()
            plt.plot(self.start_position_line.waypoints[:, 0], self.start_position_line.waypoints[:, 1],
                     color='black', linewidth=1)
            for i, start_pose in enumerate(start_poses):
                cluster = waypoints[kmeans.labels_ == i, :2]
                c = np.random.rand(3, )
                plt.scatter(cluster[:, 0], cluster[:, 1], c=c, s=5)
                plt.scatter(start_pose[0], start_pose[1], c=c, marker='o', s=30)
                plt.scatter(kmeans.cluster_centers_[i][0], kmeans.cluster_centers_[i][1], c='black', marker='*', s=30)
                plt.annotate(str(i), (start_pose[0], start_pose[1]))
                # show the orientation of the start pose
                plt.arrow(start_pose[0], start_pose[1],
                          0.5 * np.cos(start_pose[2]),
                          0.5 * np.sin(start_pose[2]), head_width=0.1, head_length=0.2, fc='blue', ec='blue')
            plt.axis('equal')
            plt.title('Start positions on track')
            plt.show()
            plt.close()

        return start_poses

    def _dynamic_opponent_reset(self, obs):
        """Reset the opponent vehicle to a new position after being overtaken by the ego vehicle."""
        ego_pose = np.array([obs['pose_x'][0], obs['pose_y'][0]])
        # find the position on the self.start_position_line that is 5m ahead of the ego vehicle
        _, _, _, closest_idx = nearest_point_on_trajectory(ego_pose, self.start_position_line.waypoints[:, :2])

        reset_dist = 15.0
        next_idx = closest_idx
        while True:
            next_idx += 1
            if next_idx >= len(self.start_position_line.waypoints):
                next_idx = 0
            if (self.start_position_line.ss[next_idx] > self.start_position_line.ss[closest_idx] and
                self.start_position_line.ss[next_idx] - self.start_position_line.ss[closest_idx] > reset_dist) or \
                    (self.start_position_line.ss[next_idx] < self.start_position_line.ss[closest_idx] and
                     self.start_position_line.ss[next_idx] + self.start_position_line.ss[-1] -
                     self.start_position_line.ss[closest_idx] > reset_dist):
                break

        pose_idx = np.argmin(np.linalg.norm(ego_pose - self.start_pose[:, :2], axis=1))
        n_split = self.config.sim.start_positions.n_split
        n_split = n_split if n_split is not None else len(self.start_pose) // self.num_agents
        pose_idx = (pose_idx + n_split) % len(self.start_pose)
        # Reset the agent further away from the ego vehicle
        agent_dists = np.linalg.norm(ego_pose - self.sim.agent_poses[1:, :2], axis=1)
        agent_idx = np.argmax(agent_dists)
        self.sim.agents[agent_idx + 1].reset(self.start_position_line.waypoints[next_idx][:3])
        # self.sim.agents[agent_idx + 1].reset(self.start_pose[pose_idx])
        # distance from this to ego
        # distance = np.linalg.norm(self.start_position_line.waypoints[next_idx][:2] - ego_pose)

    def _check_lap(self, obs):
        """ Check if the current rollout is done."""
        # This is assuming 2 agents.py
        left_t = 2
        right_t = 2

        poses_x = np.array(obs['pose_x']) - self.start_xs
        poses_y = np.array(obs['pose_y']) - self.start_ys

        delta_pt = np.dot(self.start_rot, np.stack((poses_x, poses_y), axis=0))

        temp_y = delta_pt[1, :]
        idx1 = temp_y > left_t
        idx2 = temp_y < -right_t

        temp_y[idx1] -= left_t
        temp_y[idx2] = -right_t - temp_y[idx2]
        temp_y[np.invert(np.logical_or(idx1, idx2))] = 0

        dist2 = delta_pt[0, :] ** 2 + temp_y ** 2

        # TODO: use centerline istead for calc if lap is done, dist2 can lead to laps when not finished
        # closes = dist2 <= 0.025
        closes = dist2 <= 0.01

        for i in range(self.num_agents):
            if closes[i] and not self.near_starts[i]:
                self.near_starts[i] = True
                self.toggle_list[i] += 1
            elif not closes[i] and self.near_starts[i]:
                self.near_starts[i] = False
                self.toggle_list[i] += 1

            prev_count = int(self.lap_counts[i])
            self.lap_counts[i] = self.toggle_list[i] // 2

            if self.toggle_list[i] <= 2 * self.n_laps:
                self.lap_times[i] = self.current_time

            if self.lap_counts[i] > prev_count:
                print(f'Agent {i} completed lap {self.lap_counts[i]} with time {self.lap_times[i]}')

        # Only look at the ego vehicle
        lap_done = (self.toggle_list >= 2 * self.n_laps)

        return lap_done

    def update_params(self, params, index=-1):
        """Update the vehicle parameters."""
        self.sim.update_params(params, agent_idx=index)

    def add_render_callback(self, callback_func):
        """Add extra drawing function to call during rendering."""
        self.render_callbacks.append(callback_func)
