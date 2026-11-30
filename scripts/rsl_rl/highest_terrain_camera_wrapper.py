"""Gym wrapper that keeps the viewport camera focused on the environment
with the lowest current terrain difficulty level.

Place this wrapper between the base env and RecordVideo so the camera
is updated before RecordVideo captures the rendered frame.

PausableRecordVideo, the recorder train.py places around it, can be suspended
so that the steps a runner takes for its own purposes are neither filmed nor counted.
"""

import math

import gymnasium as gym
import numpy as np


class HighestTerrainCameraWrapper(gym.Wrapper):
    """After every step and reset, moves the viewport camera to whichever
    parallel environment currently sits on the lowest terrain difficulty level.

    For flat/plane terrains with no curriculum, the wrapper is a no-op.
    """

    prev_index = -1

    def step(self, action):
        result = self.env.step(action)
        self._track_highest_terrain()
        return result

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._track_highest_terrain()
        return result

    def _track_highest_terrain(self):
        base_env = self.unwrapped

        terrain = getattr(getattr(base_env, "scene", None), "terrain", None)
        if terrain is None:
            print("got no terrain so no updating view port")
            return

        terrain_levels = getattr(terrain, "terrain_levels", None)
        if terrain_levels is None:
            return  # flat / plane terrain — no curriculum levels

        highest_idx = int(terrain_levels.argmax().item())

        vcc = getattr(base_env, "viewport_camera_controller", None)
        if vcc is None:
            return

        # Set the target environment index, then track the robot root.
        # update_view_to_asset_root() sets origin_type = "asset_root" internally
        # and the post-update callback will keep following it every render tick.
        vcc.cfg.env_index = highest_idx
        vcc.update_view_to_asset_root("robot")
        if self.prev_index != highest_idx:
            self.prev_index = highest_idx
            print(f"tracking index {self.prev_index}")


class HeadingCameraWrapper(gym.Wrapper):
    """After every step and reset, places the viewport camera at a fixed offset in the heading frame of
    one environment's robot, so that an offset ahead of the robot films it from the front whichever
    way it walks.

    The heading is the root yaw smoothed by an exponential moving average, so the camera follows a turn
    without swaying with the yaw oscillation of every step. Place it between the base env and
    RecordVideo, as HighestTerrainCameraWrapper is placed, and in its stead.
    """

    def __init__(self, env, eye, lookat, env_index: int = 0, smoothing_s: float = 1.0):
        super().__init__(env)
        self.eye = np.asarray(eye, dtype=float)
        self.lookat = np.asarray(lookat, dtype=float)
        self.env_index = env_index
        self.smoothing_s = smoothing_s
        self._yaw = None

    def step(self, action):
        result = self.env.step(action)
        self._place()
        return result

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._yaw = None
        self._place()
        return result

    def _place(self):
        base_env = self.unwrapped
        vcc = getattr(base_env, "viewport_camera_controller", None)
        if vcc is None:
            return
        quat = base_env.scene["robot"].data.root_quat_w[self.env_index].tolist()  # w, x, y, z
        w, x, y, z = quat
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        if self._yaw is None:
            self._yaw = yaw
        else:
            alpha = min(1.0, float(base_env.step_dt) / self.smoothing_s)
            # the shortest angular difference, so the average does not unwind across +/- pi
            self._yaw += alpha * math.atan2(math.sin(yaw - self._yaw), math.cos(yaw - self._yaw))
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        vcc.cfg.env_index = self.env_index
        vcc.cfg.origin_type = "asset_root"
        vcc.cfg.asset_name = "robot"
        vcc.update_view_to_asset_root("robot")
        vcc.update_view_location(eye=rot @ self.eye, lookat=rot @ self.lookat)


class PausableRecordVideo(gym.wrappers.RecordVideo):
    """gym.wrappers.RecordVideo with a paused flag, and RecordVideo exactly while unpaused, the default.

    Paused, a step passes straight to the wrapped environment, rendering no frame and leaving
    step_id where it was, so that the step trigger stays aligned with the steps of training alone
    and a clip in progress resumes at the next unpaused step. CoptOnPolicyRunner pauses it through
    every controlled evaluation. Written against gymnasium 1.2.1, whose RecordVideo.step advances
    step_id and captures a frame after stepping (rendering.py:359-374).
    """

    paused: bool = False

    def step(self, action):
        if self.paused:
            return self.env.step(action)
        return super().step(action)
