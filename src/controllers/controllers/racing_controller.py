#!/usr/bin/env python3
"""
Multi-Car Racing, Obstacle Avoidance & Overtaking Controllers
for F1TENTH Circuit Zandvoort (5 cars + 5 shaped obstacles).

Provides:
  - TrackMap: Fast Frenet (s, d) projection, curvature lookup, and obstacle awareness.
  - OpponentController: Smooth, collision-free lane-keeping + obstacle avoidance
    + car-following for the 4 opponent cars.
  - OvertakingEgoController: High-speed racing + obstacle avoidance + dynamic
    multi-car overtaking with LiDAR safety shield for the main (ego) car.
"""

import json
import math
import os
import numpy as np


MAX_STEER = 0.4189
WHEELBASE = 0.3302
TRACK_HALF_WIDTH = 1.02  # Conservative usable half-width (actual ~1.05 m)
CAR_HALF_WIDTH = 0.16    # Actual car width ~0.31 m


def _find_repo_file(rel_path):
    """Locate a file relative to the workspace root (works in src/ and install/)."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, '..', '..', '..', rel_path),
        os.path.join(here, '..', '..', '..', '..', rel_path),
        os.path.join('/mnt/d/assaignment', rel_path),
        os.path.join('d:/assaignment', rel_path),
    ]
    for p in candidates:
        p_norm = os.path.normpath(p)
        if os.path.exists(p_norm):
            return p_norm
    return None


def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class TrackMap:
    """Centerline geometry, Frenet projection, curvature, and static obstacle registry."""

    def __init__(self, centerline_path=None, obstacles_path=None):
        if centerline_path is None:
            centerline_path = _find_repo_file(os.path.join('src', 'waypoints', 'Zandvoort_centerline.csv'))
        if obstacles_path is None:
            obstacles_path = _find_repo_file(
                os.path.join('src', 'f1tenth_gym_ros', 'maps', 'Zandvoort_obstacles.json')
            )

        pts = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        self.xy = pts[:, :2].astype(np.float64)
        self.n = len(self.xy)

        # Arc length s along closed loop
        diffs = np.diff(self.xy, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        closing = float(math.hypot(self.xy[0, 0] - self.xy[-1, 0], self.xy[0, 1] - self.xy[-1, 1]))
        self.length = float(self.s[-1] + closing)

        # Tangent heading and curvature (periodic)
        x_ext = np.concatenate([self.xy[-2:, 0], self.xy[:, 0], self.xy[:2, 0]])
        y_ext = np.concatenate([self.xy[-2:, 1], self.xy[:, 1], self.xy[:2, 1]])
        dx = np.gradient(x_ext)[2:-2]
        dy = np.gradient(y_ext)[2:-2]
        self.theta = np.arctan2(dy, dx)
        self.nx = -np.sin(self.theta)  # Left unit normal
        self.ny = np.cos(self.theta)

        theta_unwrapped = np.unwrap(self.theta)
        ds_mean = max(1e-6, self.length / self.n)
        dtheta = np.gradient(theta_unwrapped)
        # Smooth curvature with a 5-point window
        raw_kappa = dtheta / ds_mean
        kernel = np.ones(5) / 5.0
        pad_k = np.concatenate([raw_kappa[-2:], raw_kappa, raw_kappa[:2]])
        self.kappa = np.convolve(pad_k, kernel, mode='valid')

        # Load static obstacles
        self.obstacles = []
        if obstacles_path and os.path.exists(obstacles_path):
            with open(obstacles_path, 'r') as f:
                self.obstacles = json.load(f)

        # Precompute physics-based forward-backward racing speed profile
        # Tuned to stay 100% collision-free even under 50-80 ms ROS/WSL latency
        self.v_profile = self._build_speed_profile(
            v_max=10.8,
            a_lat_max=2.9,
            a_brake=4.2,
            a_accel=8.0,
            obs_speed=4.6,
        )

    def _build_speed_profile(self, v_max=11.8, a_lat_max=4.2, a_brake=5.2, a_accel=7.5, obs_speed=5.4):
        """
        Compute a closed-loop forward-backward optimal velocity profile:
          1. Lateral grip limit from smoothed curvature: v <= sqrt(a_lat_max / |kappa|)
          2. Static obstacle zone speed cap
          3. Backward braking pass so the car brakes smoothly BEFORE every corner & obstacle
          4. Forward acceleration pass for smooth throttle ramp-up
        """
        n = self.n
        ds_arr = np.empty(n, dtype=np.float64)
        for i in range(n):
            nxt = (i + 1) % n
            ds_arr[i] = max(1e-3, float(math.hypot(
                self.xy[nxt, 0] - self.xy[i, 0],
                self.xy[nxt, 1] - self.xy[i, 1],
            )))

        # Use slightly wider curvature window for stability at high speed
        k_abs = np.abs(self.kappa)
        pad = np.concatenate([k_abs[-3:], k_abs, k_abs[:3]])
        k_smooth = np.convolve(pad, np.ones(7) / 7.0, mode='valid')
        k_eff = np.maximum(k_abs, k_smooth)

        v = np.minimum(v_max, np.sqrt(a_lat_max / (k_eff + 1e-4)))
        v = np.maximum(v, 3.2)

        # Cap speed across the full static obstacle lane-shift zone so braking finishes before shifting
        for obs in self.obstacles:
            s_obs = float(obs['s'])
            for i in range(n):
                ds_o = self.forward_dist(float(self.s[i]), s_obs)
                if -2.0 <= ds_o <= 8.5:
                    v[i] = min(v[i], obs_speed)

        # Backward braking pass (2 full loops to guarantee wrap-around convergence)
        for _ in range(2):
            for i in range(n - 1, -1, -1):
                nxt = (i + 1) % n
                v_allow = math.sqrt(v[nxt] * v[nxt] + 2.0 * a_brake * ds_arr[i])
                if v[i] > v_allow:
                    v[i] = v_allow

        # Forward acceleration pass (2 full loops)
        for _ in range(2):
            for i in range(n):
                nxt = (i + 1) % n
                v_allow = math.sqrt(v[i] * v[i] + 2.0 * a_accel * ds_arr[i])
                if v[nxt] > v_allow:
                    v[nxt] = v_allow

        return v

    def profile_speed(self, idx):
        return float(self.v_profile[idx % self.n])

    def wrap_s(self, s_val):
        return s_val % self.length

    def forward_dist(self, s_from, s_to):
        """Signed forward distance along track from s_from to s_to in (-L/2, L/2]."""
        d = (s_to - s_from) % self.length
        if d > 0.5 * self.length:
            d -= self.length
        return d

    def project(self, x, y, hint_idx=None):
        """Project world (x, y) to Frenet (s, d, idx, track_theta)."""
        if hint_idx is not None:
            # Local search window (+/- 25 points) for O(1) speed
            window = (np.arange(hint_idx - 25, hint_idx + 26) % self.n)
            dx = self.xy[window, 0] - x
            dy = self.xy[window, 1] - y
            d2 = dx * dx + dy * dy
            best_local = int(np.argmin(d2))
            if d2[best_local] < 9.0:
                idx = int(window[best_local])
            else:
                dx = self.xy[:, 0] - x
                dy = self.xy[:, 1] - y
                idx = int(np.argmin(dx * dx + dy * dy))
        else:
            dx = self.xy[:, 0] - x
            dy = self.xy[:, 1] - y
            idx = int(np.argmin(dx * dx + dy * dy))

        # Project onto tangent/normal at idx
        rx = x - self.xy[idx, 0]
        ry = y - self.xy[idx, 1]
        tx = math.cos(self.theta[idx])
        ty = math.sin(self.theta[idx])
        along = rx * tx + ry * ty
        lat = rx * self.nx[idx] + ry * self.ny[idx]
        s_val = self.wrap_s(self.s[idx] + along)
        return s_val, lat, idx, float(self.theta[idx])

    def frenet_to_world(self, s_target, d_lat):
        """Convert Frenet (s, d_lat) to world (x, y, track_theta)."""
        s_w = self.wrap_s(s_target)
        idx = int(np.searchsorted(self.s, s_w)) - 1
        idx = max(0, min(self.n - 1, idx))
        nxt = (idx + 1) % self.n
        seg_len = (self.s[nxt] - self.s[idx]) % self.length
        t = (s_w - self.s[idx]) / max(1e-6, seg_len)
        t = max(0.0, min(1.0, t))
        cx = self.xy[idx, 0] + t * (self.xy[nxt, 0] - self.xy[idx, 0])
        cy = self.xy[idx, 1] + t * (self.xy[nxt, 1] - self.xy[idx, 1])
        th = float(self.theta[idx])
        nx, ny = -math.sin(th), math.cos(th)
        return cx + d_lat * nx, cy + d_lat * ny, th

    def max_abs_kappa_ahead(self, s_curr, dist_ahead=10.0):
        """Maximum absolute curvature over [s_curr, s_curr + dist_ahead]."""
        i0 = int(np.searchsorted(self.s, self.wrap_s(s_curr))) % self.n
        steps = max(2, int(dist_ahead / (self.length / self.n)))
        idxs = (np.arange(i0, i0 + steps) % self.n)
        return float(np.max(np.abs(self.kappa[idxs])))

    def obstacle_safe_lane(self, s_curr, lookahead_front=8.5, lookbehind=2.2):
        """
        Check if any static obstacle is near s_curr.
        Returns (has_obs, safe_d, min_ds) where safe_d is the center of the open lane
        on the opposite side of the obstacle.
        """
        best_obs = None
        best_abs_ds = 1e9
        for obs in self.obstacles:
            ds = self.forward_dist(s_curr, float(obs['s']))
            if -lookbehind <= ds <= lookahead_front:
                if abs(ds) < best_abs_ds:
                    best_abs_ds = abs(ds)
                    best_obs = (obs, ds)
        if best_obs is None:
            return False, 0.0, 99.0
        obs, ds = best_obs
        obs_lat = float(obs['lat'])
        # Obstacle is at +0.42 (left) -> pass on right at -0.46 (exact center of open lane)
        # Obstacle is at -0.42 (right) -> pass on left at +0.46
        safe_d = -0.46 if obs_lat > 0.0 else +0.46
        return True, safe_d, ds


def _pure_pursuit_steer(x, y, yaw, tx, ty, lookahead):
    """Compute Ackermann steering angle toward world target (tx, ty)."""
    dx = tx - x
    dy = ty - y
    cos_y = math.cos(-yaw)
    sin_y = math.sin(-yaw)
    local_x = dx * cos_y - dy * sin_y
    local_y = dx * sin_y + dy * cos_y
    ld = max(0.4, math.hypot(local_x, local_y))
    curvature = 2.0 * local_y / (ld * ld)
    steer = math.atan(WHEELBASE * curvature)
    return float(np.clip(steer, -MAX_STEER, MAX_STEER))


def _lidar_safety_shield(ranges, angle_min, angle_inc, steer, speed, min_speed=1.5):
    """
    Lightweight LiDAR safety shield:
    Prevents wall/obstacle/car collisions if anything unexpected enters close range.
    """
    if ranges is None or len(ranges) == 0:
        return steer, speed
    arr = np.asarray(ranges, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=10.0, posinf=30.0, neginf=0.0)
    n = len(arr)
    center = int(round((-angle_min) / angle_inc))
    center = max(0, min(n - 1, center))

    # Side clearance repulsion (avoid grazing walls or cars at +/- 25..75 deg)
    i_l1 = min(n - 1, center + int(math.radians(22) / angle_inc))
    i_l2 = min(n - 1, center + int(math.radians(75) / angle_inc))
    i_r1 = max(0, center - int(math.radians(75) / angle_inc))
    i_r2 = max(0, center - int(math.radians(22) / angle_inc))

    left_min = float(np.min(arr[i_l1:i_l2 + 1])) if i_l2 > i_l1 else 2.0
    right_min = float(np.min(arr[i_r1:i_r2 + 1])) if i_r2 > i_r1 else 2.0

    repulse = 0.0
    side_thresh = 0.42
    if left_min < side_thresh:
        repulse -= 0.65 * (side_thresh - left_min) / side_thresh
    if right_min < side_thresh:
        repulse += 0.65 * (side_thresh - right_min) / side_thresh

    # Narrow front cone (+/- 10 deg) emergency check
    cone = max(1, int(math.radians(10.0) / angle_inc))
    front_slice = arr[max(0, center - cone):min(n, center + cone + 1)]
    front_min = float(np.min(front_slice)) if len(front_slice) > 0 else 10.0

    if front_min < 0.85:
        if left_min > right_min:
            repulse += 0.22 * (0.85 - front_min) / 0.85
        else:
            repulse -= 0.22 * (0.85 - front_min) / 0.85
        speed = min(speed, max(min_speed, front_min * 2.4))

    steer_out = float(np.clip(steer + repulse, -MAX_STEER, MAX_STEER))
    return steer_out, speed


class OpponentController:
    """
    Safe, smooth, collision-free controller for an opponent car.
    Holds a clean cruising lane (slightly right of centerline on open stretches,
    smoothly weaving around all 5 static obstacles) and yields longitudinal spacing
    if another car is directly ahead.
    """

    def __init__(self, track_map, car_id=1, base_speed=3.5, preferred_lane=-0.26):
        self.track = track_map
        self.car_id = car_id
        self.base_speed = base_speed
        self.preferred_lane = preferred_lane
        self.hint_idx = None
        self.curr_lat_target = preferred_lane
        self.prev_steer = 0.0

    def act(self, pose, ranges, other_poses=None, angle_min=-2.35, angle_inc=4.7 / 1080.0):
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        s, d, idx, _ = self.track.project(x, y, self.hint_idx)
        self.hint_idx = idx

        # 1. Choose target lateral lane (obstacle avoidance overrides preferred lane)
        has_obs, safe_d, obs_ds = self.track.obstacle_safe_lane(s, lookahead_front=8.0, lookbehind=1.8)
        desired_d = safe_d if has_obs else self.preferred_lane

        # Smooth lateral lane transition
        self.curr_lat_target += np.clip(desired_d - self.curr_lat_target, -0.05, 0.05)

        # 2. Curvature-based speed profile
        max_k = self.track.max_abs_kappa_ahead(s, dist_ahead=7.5)
        if max_k > 0.22:
            speed = min(self.base_speed, 2.4)
        elif max_k > 0.14:
            speed = min(self.base_speed, 2.9)
        elif max_k > 0.08:
            speed = min(self.base_speed, 3.3)
        else:
            speed = self.base_speed

        if has_obs:
            speed = min(speed, 2.8)

        # 3. Car-following safety: never rear-end another car in the same lane
        if other_poses:
            for op in other_poses:
                os_s, os_d, _, _ = self.track.project(float(op[0]), float(op[1]))
                ds = self.track.forward_dist(s, os_s)
                if 0.2 < ds < 3.2 and abs(os_d - d) < 0.55:
                    # Slow down smoothly to maintain safe gap
                    gap_speed = max(1.2, (ds - 1.1) * 1.6)
                    speed = min(speed, gap_speed)

        # 4. Pure-pursuit steering
        lookahead = float(np.clip(0.95 + 0.22 * speed, 1.0, 2.1))
        tx, ty, _ = self.track.frenet_to_world(s + lookahead, self.curr_lat_target)
        raw_steer = _pure_pursuit_steer(x, y, yaw, tx, ty, lookahead)
        steer = 0.72 * raw_steer + 0.28 * self.prev_steer

        # 5. LiDAR safety shield
        steer, speed = _lidar_safety_shield(ranges, angle_min, angle_inc, steer, speed, min_speed=1.0)
        self.prev_steer = steer
        return steer, speed


class OvertakingEgoController:
    """
    High-speed racing, obstacle avoidance, and dynamic multi-car overtaking
    controller for the main (ego) car.
    """

    def __init__(self, track_map):
        self.track = track_map
        self.hint_idx = None
        self.curr_lat_target = 0.0
        self.prev_steer = 0.0
        self.overtaking_state = 'CRUISE'  # 'CRUISE', 'OVERTAKE_L', 'OVERTAKE_R', 'FOLLOW', 'OBSTACLE'

    def act(self, pose, ranges, opp_poses=None, angle_min=-2.35, angle_inc=4.7 / 1080.0, current_speed=None, lead_time=0.05):
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        # Lead-time pose prediction compensates for ROS/WSL scan->drive latency
        v_est = float(current_speed) if current_speed is not None else 4.0
        if lead_time > 0.0 and v_est > 0.5:
            x_pred = x + v_est * math.cos(yaw) * lead_time
            y_pred = y + v_est * math.sin(yaw) * lead_time
        else:
            x_pred, y_pred = x, y
        s, d, idx, _ = self.track.project(x_pred, y_pred, self.hint_idx)
        self.hint_idx = idx

        # 1. Check static obstacles ahead
        has_obs, obs_safe_d, obs_ds = self.track.obstacle_safe_lane(s, lookahead_front=8.5, lookbehind=2.0)

        # 2. Find closest opponent car ahead (or alongside)
        nearest_opp = None
        nearest_ds = 999.0
        if opp_poses:
            for op in opp_poses:
                os_s, os_d, _, _ = self.track.project(float(op[0]), float(op[1]))
                ds = self.track.forward_dist(s, os_s)
                if -1.2 <= ds <= 13.0:
                    if ds < nearest_ds:
                        nearest_ds = ds
                        nearest_opp = (os_s, os_d, ds)

        # 3. Curvature ahead & physics-based forward-backward racing speed
        near_k = self.track.max_abs_kappa_ahead(s, dist_ahead=11.0)
        target_speed = self.track.profile_speed(idx)

        # 4. Lane selection & overtaking logic
        desired_d = 0.0
        self.overtaking_state = 'CRUISE'

        if has_obs:
            # Static obstacle zone [-2.0m, +8.5m]: strictly hold the open lane and follow any car ahead
            desired_d = obs_safe_d
            target_speed = min(target_speed, 4.6)
            self.overtaking_state = 'OBSTACLE'
            if nearest_opp is not None and 0.0 < nearest_opp[2] < 6.5:
                follow_v = math.sqrt(max(0.0, 2.0 * 4.2 * max(0.0, nearest_opp[2] - 1.7)) + 2.0 * 2.0)
                target_speed = min(target_speed, follow_v)
        elif nearest_opp is not None:
            os_s, os_d, ds = nearest_opp
            # Check if an obstacle is near the opponent car (matching opponent's 8m lookahead + margin)
            opp_near_obs, opp_obs_safe_d, _ = self.track.obstacle_safe_lane(
                os_s, lookahead_front=9.5, lookbehind=2.8
            )
            if opp_near_obs:
                # Do NOT squeeze 2 cars beside a static obstacle: follow safely on obstacle's open side
                desired_d = opp_obs_safe_d
                self.overtaking_state = 'FOLLOW'
                if ds > 0.0 and ds < 7.5:
                    follow_v = math.sqrt(max(0.0, 2.0 * 4.2 * max(0.0, ds - 1.7)) + 2.0 * 2.0)
                    target_speed = min(target_speed, follow_v)
            elif near_k > 0.15 and ds > 0.6:
                # Tight corner/hairpin ahead: wait until corner exit to pass cleanly
                desired_d = float(np.clip(os_d, -0.35, 0.35))
                self.overtaking_state = 'FOLLOW'
                if ds < 7.5:
                    follow_v = math.sqrt(max(0.0, 2.0 * 4.2 * max(0.0, ds - 1.6)) + 2.2 * 2.2)
                    target_speed = min(target_speed, follow_v)
            else:
                # Clear to overtake! Pick the wider open side relative to the opponent
                left_room = TRACK_HALF_WIDTH - os_d
                right_room = TRACK_HALF_WIDTH + os_d
                if left_room >= right_room:
                    desired_d = +0.44
                    self.overtaking_state = 'OVERTAKE_L'
                else:
                    desired_d = -0.44
                    self.overtaking_state = 'OVERTAKE_R'

                # Smoothly cap passing speed when near/alongside another car for crisp lateral control
                pass_cap = math.sqrt(5.4 * 5.4 + 2.0 * 4.2 * max(0.0, ds - 3.5))
                target_speed = min(target_speed, pass_cap)

                # Ensure full lateral clearance BEFORE pulling alongside the opponent
                lat_sep = abs(d - os_d)
                if 0.0 < ds < 4.5 and lat_sep < 0.62:
                    yield_v = math.sqrt(max(0.0, 2.0 * 4.2 * max(0.0, ds - 1.5)) + 2.0 * 2.0)
                    target_speed = min(target_speed, yield_v)

                # Also respect any static obstacle we are currently passing
                if has_obs and obs_ds < 3.5:
                    desired_d = obs_safe_d
                    target_speed = min(target_speed, 4.6)

        # Smooth lateral lane change (gentle enough to never overshoot walls even with ROS lag)
        lat_step = 0.022 if self.overtaking_state in ('OVERTAKE_L', 'OVERTAKE_R', 'OBSTACLE') else 0.018
        self.curr_lat_target += float(np.clip(desired_d - self.curr_lat_target, -lat_step, lat_step))
        self.curr_lat_target = float(np.clip(self.curr_lat_target, -0.48, 0.48))

        # 6. Speed-adaptive pure-pursuit steering (evaluated from predicted pose)
        lookahead = float(np.clip(1.05 + 0.19 * target_speed, 1.35, 2.95))
        tx, ty, _ = self.track.frenet_to_world(s + lookahead, self.curr_lat_target)
        raw_steer = _pure_pursuit_steer(x_pred, y_pred, yaw, tx, ty, lookahead)
        steer = 0.78 * raw_steer + 0.22 * self.prev_steer

        # 7. LiDAR safety shield
        steer, target_speed = _lidar_safety_shield(
            ranges, angle_min, angle_inc, steer, target_speed, min_speed=1.5
        )
        self.prev_steer = steer
        return steer, target_speed
