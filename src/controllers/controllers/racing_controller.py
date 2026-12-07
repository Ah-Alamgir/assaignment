#!/usr/bin/env python3
"""
OPTION 2: Minimum-Curvature Obstacle-Aware Racing Line
        + Forward-Backward Friction-Circle Velocity Profile
        + Adaptive Stanley Front-Axle Steering Controller
for F1TENTH Circuit Zandvoort (5 cars + 5 shaped obstacles).
"""

import json
import math
import os
import numpy as np
from scipy.optimize import minimize


MAX_STEER = 0.4189
WHEELBASE = 0.3302
TRACK_HALF_WIDTH = 1.02
CAR_HALF_WIDTH = 0.16


def _find_repo_file(rel_path):
    """Locate a repository data file (e.g., centerline CSV or obstacles JSON) across candidate paths."""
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
    """Wrap an angle in radians into the [-pi, pi) range."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class TrackMap:
    """Centerline + Minimum-Curvature Obstacle-Aware Racing Line + Friction-Circle Speed Profile."""

    def __init__(self, centerline_path=None, obstacles_path=None):
        """Load track centerline and obstacles, then compute the racing line and speed profiles."""
        if centerline_path is None:
            centerline_path = _find_repo_file(os.path.join('src', 'waypoints', 'Zandvoort_centerline.csv'))
        if obstacles_path is None:
            obstacles_path = _find_repo_file(
                os.path.join('src', 'f1tenth_gym_ros', 'maps', 'Zandvoort_obstacles.json')
            )

        pts = np.loadtxt(centerline_path, delimiter=',', skiprows=1)
        self.xy = pts[:, :2].astype(np.float64)
        self.n = len(self.xy)

        diffs = np.diff(self.xy, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        self.s = np.concatenate([[0.0], np.cumsum(ds)])
        closing = float(math.hypot(self.xy[0, 0] - self.xy[-1, 0], self.xy[0, 1] - self.xy[-1, 1]))
        self.length = float(self.s[-1] + closing)

        x_ext = np.concatenate([self.xy[-2:, 0], self.xy[:, 0], self.xy[:2, 0]])
        y_ext = np.concatenate([self.xy[-2:, 1], self.xy[:, 1], self.xy[:2, 1]])
        dx = np.gradient(x_ext)[2:-2]
        dy = np.gradient(y_ext)[2:-2]
        self.theta = np.arctan2(dy, dx)
        self.nx = -np.sin(self.theta)
        self.ny = np.cos(self.theta)

        theta_unwrapped = np.unwrap(self.theta)
        ds_mean = max(1e-6, self.length / self.n)
        raw_kappa = np.gradient(theta_unwrapped) / ds_mean
        pad_k = np.concatenate([raw_kappa[-2:], raw_kappa, raw_kappa[:2]])
        self.kappa = np.convolve(pad_k, np.ones(5) / 5.0, mode='valid')

        self.obstacles = []
        if obstacles_path and os.path.exists(obstacles_path):
            with open(obstacles_path, 'r') as f:
                self.obstacles = json.load(f)

        self.race_d, self.race_xy, self.race_theta, self.race_kappa = self._compute_min_curvature_line(
            max_lat=0.22
        )

        self.v_profile = self._build_speed_profile(
            kappa_arr=self.race_kappa,
            xy_arr=self.race_xy,
            v_max=11.8,
            a_lat_max=4.3,
            a_brake=4.1,
            a_accel=8.5,
            obs_speed=8.2,
        )

        self.off_line_v_profile = self._build_speed_profile(
            kappa_arr=self.kappa,
            xy_arr=self.xy,
            v_max=11.0,
            a_lat_max=3.45,
            a_brake=3.9,
            a_accel=8.5,
            obs_speed=8.2,
        )

    def _compute_min_curvature_line(self, max_lat=0.30, stride=6):
        """Optimize lateral offsets along the centerline to minimize curvature while avoiding obstacles."""
        n = self.n
        ctrl_idx = np.arange(0, n, stride)
        m = len(ctrl_idx)

        cx = self.xy[ctrl_idx, 0]
        cy = self.xy[ctrl_idx, 1]
        cnx = self.nx[ctrl_idx]
        cny = self.ny[ctrl_idx]
        cs = self.s[ctrl_idx]

        lb = np.full(m, -max_lat, dtype=np.float64)
        ub = np.full(m, +max_lat, dtype=np.float64)
        x0 = np.zeros(m, dtype=np.float64)

        for obs in self.obstacles:
            s_obs = float(obs['s'])
            obs_lat = float(obs['lat'])
            for j in range(m):
                ds_o = self.forward_dist(float(cs[j]), s_obs)
                if -2.5 <= ds_o <= 4.5:
                    if obs_lat > 0.0:
                        lb[j], ub[j] = -0.50, -0.38
                        x0[j] = -0.45
                    else:
                        lb[j], ub[j] = +0.38, +0.50
                        x0[j] = +0.45

        def objective(alpha):
            px = cx + alpha * cnx
            py = cy + alpha * cny
            ddx = np.roll(px, -1) - 2.0 * px + np.roll(px, 1)
            ddy = np.roll(py, -1) - 2.0 * py + np.roll(py, 1)
            da = np.roll(alpha, -1) - alpha
            return float(np.sum(ddx * ddx + ddy * ddy)) + 0.08 * float(np.sum(da * da))

        res = minimize(objective, x0, method='L-BFGS-B', bounds=list(zip(lb, ub)), options={'maxiter': 80})
        alpha_ctrl = res.x

        s_ext = np.concatenate([cs - self.length, cs, cs + self.length])
        a_ext = np.concatenate([alpha_ctrl, alpha_ctrl, alpha_ctrl])
        race_d = np.interp(self.s, s_ext, a_ext)
        pad = np.concatenate([race_d[-3:], race_d, race_d[:3]])
        race_d = np.convolve(pad, np.ones(7) / 7.0, mode='valid')

        race_xy = np.column_stack([
            self.xy[:, 0] + race_d * self.nx,
            self.xy[:, 1] + race_d * self.ny,
        ])

        rx_ext = np.concatenate([race_xy[-2:, 0], race_xy[:, 0], race_xy[:2, 0]])
        ry_ext = np.concatenate([race_xy[-2:, 1], race_xy[:, 1], race_xy[:2, 1]])
        rdx = np.gradient(rx_ext)[2:-2]
        rdy = np.gradient(ry_ext)[2:-2]
        race_theta = np.arctan2(rdy, rdx)
        rth_u = np.unwrap(race_theta)
        rds = np.maximum(1e-4, np.hypot(rdx, rdy))
        rk = np.gradient(rth_u) / rds
        pad_rk = np.concatenate([rk[-3:], rk, rk[:3]])
        race_kappa = np.convolve(pad_rk, np.ones(7) / 7.0, mode='valid')
        return race_d, race_xy, race_theta, race_kappa

    def _build_speed_profile(self, kappa_arr, xy_arr, v_max=11.0, a_lat_max=2.95, a_brake=4.1, a_accel=8.0, obs_speed=4.7):
        """Generate a forward-backward friction-circle velocity profile respecting curvature and obstacles."""
        n = self.n
        ds_arr = np.empty(n, dtype=np.float64)
        for i in range(n):
            nxt = (i + 1) % n
            ds_arr[i] = max(1e-3, float(math.hypot(
                xy_arr[nxt, 0] - xy_arr[i, 0],
                xy_arr[nxt, 1] - xy_arr[i, 1],
            )))

        k_abs = np.abs(kappa_arr)
        pad = np.concatenate([k_abs[-3:], k_abs, k_abs[:3]])
        k_smooth = np.convolve(pad, np.ones(7) / 7.0, mode='valid')
        k_eff = np.maximum(k_abs, k_smooth)

        v = np.minimum(v_max, np.sqrt(a_lat_max / (k_eff + 1e-4)))
        v = np.maximum(v, 3.3)

        for obs in self.obstacles:
            s_obs = float(obs['s'])
            for i in range(n):
                ds_o = self.forward_dist(float(self.s[i]), s_obs)
                if -2.0 <= ds_o <= 7.5:
                    v[i] = min(v[i], obs_speed)

        for _ in range(2):
            for i in range(n - 1, -1, -1):
                nxt = (i + 1) % n
                v_allow = math.sqrt(v[nxt] * v[nxt] + 2.0 * a_brake * ds_arr[i])
                if v[i] > v_allow:
                    v[i] = v_allow

        for _ in range(2):
            for i in range(n):
                nxt = (i + 1) % n
                v_allow = math.sqrt(v[i] * v[i] + 2.0 * a_accel * ds_arr[i])
                if v[nxt] > v_allow:
                    v[nxt] = v_allow

        return v

    def profile_speed(self, idx):
        """Return the racing-line target speed at track index idx."""
        return float(self.v_profile[idx % self.n])

    def off_line_speed(self, idx):
        """Return the off-line (overtaking) target speed at track index idx."""
        return float(self.off_line_v_profile[idx % self.n])

    def race_lat(self, idx):
        """Return the racing-line lateral offset at track index idx."""
        return float(self.race_d[idx % self.n])

    def wrap_s(self, s_val):
        """Wrap arc-length coordinate s_val into [0, track_length)."""
        return s_val % self.length

    def forward_dist(self, s_from, s_to):
        """Compute forward arc-length distance from s_from to s_to along the closed track."""
        d = (s_to - s_from) % self.length
        if d > 0.5 * self.length:
            d -= self.length
        return d

    def project(self, x, y, hint_idx=None):
        """Project world coordinates (x, y) onto the track centerline, returning (idx, s, d)."""
        if hint_idx is not None:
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

        rx = x - self.xy[idx, 0]
        ry = y - self.xy[idx, 1]
        tx = math.cos(self.theta[idx])
        ty = math.sin(self.theta[idx])
        along = rx * tx + ry * ty
        lat = rx * self.nx[idx] + ry * self.ny[idx]
        s_val = self.wrap_s(self.s[idx] + along)
        return s_val, lat, idx, float(self.theta[idx])

    def frenet_to_world(self, s_target, d_lat):
        """Convert Frenet coordinates (s_target, d_lat) back to world (x, y, path_theta, kappa)."""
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
        """Return the maximum absolute track curvature within dist_ahead meters of s_curr."""
        i0 = int(np.searchsorted(self.s, self.wrap_s(s_curr))) % self.n
        steps = max(2, int(dist_ahead / (self.length / self.n)))
        idxs = (np.arange(i0, i0 + steps) % self.n)
        return float(np.max(np.abs(self.kappa[idxs])))

    def obstacle_safe_lane(self, s_curr, lookahead_front=8.5, lookbehind=2.2):
        """Determine a safe lateral offset to avoid nearby static obstacles."""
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
        safe_d = -0.46 if float(obs['lat']) > 0.0 else +0.46
        return True, safe_d, ds


def _pure_pursuit_steer(x, y, yaw, tx, ty, lookahead):
    """Compute Pure Pursuit steering angle toward target (tx, ty) at lookahead distance."""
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


def _stanley_steer(yaw, path_theta, lat_actual, lat_target, path_kappa, speed, k_e=1.15, k_soft=3.2):
    """Compute Stanley front-axle steering angle with curvature feedforward."""
    """
    Adaptive Stanley front-axle steering law with curvature feedforward & phase-lag damping:
      delta = 0.72 * psi_err + atan2(k_e * e_ct, v + k_soft) + 0.55 * atan(L * kappa)
    """
    psi_err = _wrap_angle(path_theta - yaw)
    e_ct = lat_target - lat_actual
    cross_term = math.atan2(k_e * e_ct, max(0.5, float(speed)) + k_soft)
    ff_term = math.atan(WHEELBASE * path_kappa)
    return float(np.clip(0.72 * psi_err + cross_term + 0.55 * ff_term, -MAX_STEER, MAX_STEER))


def _lidar_safety_shield(ranges, angle_min, angle_inc, steer, speed, min_speed=1.5):
    """Adjust steering and cap speed using LiDAR ranges to prevent imminent collisions."""
    if ranges is None or len(ranges) == 0:
        return steer, speed
    arr = np.asarray(ranges, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=10.0, posinf=30.0, neginf=0.0)
    n = len(arr)
    center = int(round((-angle_min) / angle_inc))
    center = max(0, min(n - 1, center))

    i_l1 = min(n - 1, center + int(math.radians(22) / angle_inc))
    i_l2 = min(n - 1, center + int(math.radians(75) / angle_inc))
    i_r1 = max(0, center - int(math.radians(75) / angle_inc))
    i_r2 = max(0, center - int(math.radians(22) / angle_inc))

    left_min = float(np.min(arr[i_l1:i_l2 + 1])) if i_l2 > i_l1 else 2.0
    right_min = float(np.min(arr[i_r1:i_r2 + 1])) if i_r2 > i_r1 else 2.0

    repulse = 0.0
    side_thresh = 0.42
    if left_min < side_thresh:
        repulse -= 0.62 * (side_thresh - left_min) / side_thresh
    if right_min < side_thresh:
        repulse += 0.62 * (side_thresh - right_min) / side_thresh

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


def _ego_follow_speed(ds_gap):
    """Compute a safe following speed based on the longitudinal gap ds_gap to a lead car."""
    if ds_gap <= 1.40:
        return 0.4
    if ds_gap < 2.25:
        return 0.4 + 1.6 * (ds_gap - 1.40) / 0.85
    return math.sqrt(2.0 * 2.0 + 2.0 * 3.6 * (ds_gap - 2.25))


def _ego_safety_shield(ranges, angle_min, angle_inc, steer, speed, d_track, min_speed=1.8):
    """Ego-specific LiDAR safety shield that avoids walls and obstacles."""
    if ranges is None or len(ranges) == 0 or angle_inc <= 0.0:
        return steer, speed
    arr = np.nan_to_num(np.asarray(ranges, dtype=np.float32), nan=10.0, posinf=30.0, neginf=0.0)
    n = len(arr)
    center = max(0, min(n - 1, int(round((-angle_min) / angle_inc))))

    i_l1 = min(n - 1, center + int(math.radians(20.0) / angle_inc))
    i_l2 = min(n - 1, center + int(math.radians(75.0) / angle_inc))
    i_r1 = max(0, center - int(math.radians(75.0) / angle_inc))
    i_r2 = max(0, center - int(math.radians(20.0) / angle_inc))

    left_min = float(np.min(arr[i_l1:i_l2 + 1])) if i_l2 > i_l1 else 2.0
    right_min = float(np.min(arr[i_r1:i_r2 + 1])) if i_r2 > i_r1 else 2.0

    repulse = 0.0
    side_thresh = 0.41
    if left_min < side_thresh and d_track > -0.45:
        repulse -= 0.62 * (side_thresh - left_min) / side_thresh
    if right_min < side_thresh and d_track < +0.45:
        repulse += 0.62 * (side_thresh - right_min) / side_thresh

    cone = max(1, int(math.radians(10.0) / angle_inc))
    front_min = float(np.min(arr[max(0, center - cone):min(n, center + cone + 1)]))
    if front_min < 0.80:
        if left_min > right_min and d_track < 0.45:
            repulse += 0.22 * (0.80 - front_min) / 0.80
        elif right_min >= left_min and d_track > -0.45:
            repulse -= 0.22 * (0.80 - front_min) / 0.80
        speed = min(speed, max(min_speed, front_min * 2.8))

    close_cone = max(1, int(math.radians(25.0) / angle_inc))
    close_min = float(np.min(arr[max(0, center - close_cone):min(n, center + close_cone + 1)]))
    if close_min < 0.68:
        speed = min(speed, max(0.4, (close_min - 0.30) * 3.5))

    return float(np.clip(steer + repulse, -MAX_STEER, MAX_STEER)), speed


class OpponentController:
    """Safe, smooth, collision-free controller for the 4 opponent cars."""

    def __init__(self, track_map, car_id=1, base_speed=3.5, preferred_lane=-0.26):
        """Initialize an opponent controller with a preferred cruising lane and base speed."""
        self.track = track_map
        self.car_id = car_id
        self.base_speed = base_speed
        self.preferred_lane = preferred_lane
        self.hint_idx = None
        self.curr_lat_target = preferred_lane
        self.prev_steer = 0.0

    def act(self, pose, ranges, other_poses=None, angle_min=-2.35, angle_inc=4.7 / 1080.0):
        """Compute (steering_angle, speed) for an opponent car avoiding obstacles and other cars."""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        s, d, idx, _ = self.track.project(x, y, self.hint_idx)
        self.hint_idx = idx

        has_obs, safe_d, _ = self.track.obstacle_safe_lane(s, lookahead_front=8.0, lookbehind=1.8)
        desired_d = safe_d if has_obs else self.preferred_lane
        self.curr_lat_target += float(np.clip(desired_d - self.curr_lat_target, -0.05, 0.05))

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

        if other_poses:
            for op in other_poses:
                os_s, os_d, _, _ = self.track.project(float(op[0]), float(op[1]))
                ds = self.track.forward_dist(s, os_s)
                if 0.2 < ds < 3.2 and abs(os_d - d) < 0.55:
                    gap_speed = max(1.2, (ds - 1.1) * 1.6)
                    speed = min(speed, gap_speed)

        lookahead = float(np.clip(0.95 + 0.22 * speed, 1.0, 2.1))
        tx, ty, _ = self.track.frenet_to_world(s + lookahead, self.curr_lat_target)
        raw_steer = _pure_pursuit_steer(x, y, yaw, tx, ty, lookahead)
        steer = 0.72 * raw_steer + 0.28 * self.prev_steer
        steer, speed = _lidar_safety_shield(ranges, angle_min, angle_inc, steer, speed, min_speed=1.0)
        self.prev_steer = steer
        return steer, speed


class OvertakingEgoController:
    """
    OPTION 2: Minimum-Curvature Racing Line + Friction-Circle Profile + Adaptive Stanley Controller.
    """

    def __init__(self, track_map):
        """Initialize the overtaking ego controller with TrackMap and lane-change state."""
        self.track = track_map
        self.hint_idx = None
        self.curr_lat_target = 0.0
        self.prev_steer = 0.0
        self.lead_smooth = 0.03
        self.prev_speed_cmd = 4.0
        self.overtaking_state = 'RACELINE'

    def act(self, pose, ranges, opp_poses=None, angle_min=-2.35, angle_inc=4.7 / 1080.0, current_speed=None, lead_time=0.05):
        """Compute (steering_angle, speed) for the ego car with racing-line tracking and overtaking."""
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        v_est = float(current_speed) if current_speed is not None else self.prev_speed_cmd

        lt_raw = max(0.0, min(0.095, float(lead_time)))
        if lt_raw > self.lead_smooth:
            self.lead_smooth = 0.60 * lt_raw + 0.40 * self.lead_smooth
        else:
            self.lead_smooth = 0.97 * self.lead_smooth + 0.03 * lt_raw
        lt = self.lead_smooth

        lead_dist = WHEELBASE + min(0.28, max(0.0, 0.35 * v_est * lt))
        xf = x + lead_dist * math.cos(yaw)
        yf = y + lead_dist * math.sin(yaw)

        s, d, idx, _ = self.track.project(xf, yf, self.hint_idx)
        self.hint_idx = idx

        has_obs, obs_safe_d, obs_ds = self.track.obstacle_safe_lane(s, lookahead_front=8.5, lookbehind=2.0)

        opps = []
        if opp_poses:
            for op in opp_poses:
                os_s, os_d, _, _ = self.track.project(float(op[0]), float(op[1]))
                ds = self.track.forward_dist(s, os_s)
                if -1.0 <= ds <= 13.0:
                    opps.append((ds, os_s, os_d))
            opps.sort(key=lambda z: z[0])
        opps_ahead = [o for o in opps if o[0] > 0.0]
        opps_side = [o for o in opps if -0.85 <= o[0] <= 0.0]

        near_k = max(
            self.track.max_abs_kappa_ahead(s, dist_ahead=7.5),
            self.track.max_abs_kappa_ahead(self.track.wrap_s(s - 1.5), dist_ahead=3.0),
        )
        target_speed = self.track.profile_speed(idx)
        off_speed = self.track.off_line_speed(idx)
        desired_d = self.track.race_lat(idx)
        self.overtaking_state = 'RACELINE'

        if has_obs:
            desired_d = obs_safe_d
            target_speed = min(target_speed, 8.2)
            self.overtaking_state = 'OBSTACLE'
            for ds_i, _, os_d_i in opps_ahead:
                if ds_i <= 9.5 and (abs(obs_safe_d - os_d_i) < 0.78 or abs(d - os_d_i) < 0.70):
                    target_speed = min(target_speed, _ego_follow_speed(ds_i))
        elif opps_ahead:
            ds, os_s, os_d = opps_ahead[0]
            opp_near_obs, opp_obs_safe_d, _ = self.track.obstacle_safe_lane(
                os_s, lookahead_front=8.5, lookbehind=2.2
            )
            if opp_near_obs:
                desired_d = opp_obs_safe_d
                target_speed = min(target_speed, off_speed)
                self.overtaking_state = 'FOLLOW'
                if ds < 10.5:
                    target_speed = min(target_speed, _ego_follow_speed(ds))
            elif near_k > 0.21 and ds > 0.4 and abs(d - os_d) < 0.56:
                desired_d = float(np.clip(os_d, -0.35, 0.35))
                target_speed = min(target_speed, off_speed)
                self.overtaking_state = 'FOLLOW'
                if ds < 9.5:
                    target_speed = min(target_speed, _ego_follow_speed(ds))
            else:
                left_room = TRACK_HALF_WIDTH - os_d
                right_room = TRACK_HALF_WIDTH + os_d
                desired_d = +0.40 if left_room >= right_room else -0.40
                if ds < 1.2 and abs(d - os_d) >= 0.45:
                    desired_d = +0.40 if d > os_d else -0.40
                for _, _, os_d_side in opps_side:
                    if abs(desired_d - os_d_side) < 0.52:
                        desired_d = +0.40 if d >= os_d_side else -0.40
                self.overtaking_state = 'OVERTAKE_L' if desired_d > 0 else 'OVERTAKE_R'

                target_speed = min(target_speed, off_speed, 8.2)
                if len(opps_ahead) >= 2 and opps_ahead[1][0] < 9.0 and abs(opps_ahead[1][2] - os_d) > 0.3:
                    target_speed = min(target_speed, 7.0)
                if abs(desired_d - d) > 0.14 or abs(desired_d - self.curr_lat_target) > 0.04:
                    target_speed = min(target_speed, 7.2)

                for ds_i, _, os_d_i in opps_ahead:
                    if ds_i < 9.5 and (abs(d - os_d_i) < 0.65 or (ds_i < 4.5 and abs(desired_d - os_d_i) < 0.65)):
                        target_speed = min(target_speed, _ego_follow_speed(ds_i))

        if lt > 0.045:
            scale = max(0.75, 1.0 - 4.8 * (lt - 0.045))
            cap = max(3.5, 11.4 - 55.0 * (lt - 0.045))
            target_speed = min(cap, target_speed * scale)

        if self.overtaking_state == 'OBSTACLE' and obs_ds < 4.5:
            lat_step = min(0.018, max(0.006, 0.25 * max(v_est, 1.0) * 0.01))
        elif self.overtaking_state in ('OVERTAKE_L', 'OVERTAKE_R'):
            lat_step = min(0.011, max(0.005, 0.16 * max(v_est, 1.0) * 0.01))
        else:
            lat_step = 0.015
        self.curr_lat_target += float(np.clip(desired_d - self.curr_lat_target, -lat_step, lat_step))
        self.curr_lat_target = float(np.clip(self.curr_lat_target, -0.45, 0.45))

        la_s = self.track.wrap_s(s + float(np.clip(0.30 + (0.055 + 0.35 * lt) * target_speed, 0.40, 1.30)))
        la_idx = int(np.searchsorted(self.track.s, la_s)) % self.track.n
        path_th = float(self.track.race_theta[la_idx]) if self.overtaking_state == 'RACELINE' else float(self.track.theta[la_idx])
        path_k = float(self.track.race_kappa[la_idx]) if self.overtaking_state == 'RACELINE' else float(self.track.kappa[la_idx])

        k_e_base = 1.65 if abs(d) > 0.48 else (1.20 if abs(d) > 0.35 else 1.05)
        k_e_eff = k_e_base / (1.0 + 2.5 * lt)
        stanley_cmd = _stanley_steer(
            yaw=yaw,
            path_theta=path_th,
            lat_actual=d,
            lat_target=self.curr_lat_target,
            path_kappa=path_k,
            speed=max(v_est, 1.0),
            k_e=k_e_eff,
            k_soft=3.2,
        )
        local_k = max(abs(path_k), self.track.max_abs_kappa_ahead(s, dist_ahead=3.0))
        pp_la = float(np.clip(
            (0.60 + (0.19 + 0.30 * lt) * max(v_est, 0.5 * target_speed)) / (1.0 + 1.5 * local_k),
            0.72,
            2.80,
        ))
        tx, ty, _ = self.track.frenet_to_world(self.track.wrap_s(s + pp_la), self.curr_lat_target)
        pp_cmd = _pure_pursuit_steer(xf, yf, yaw, tx, ty, pp_la)
        w_st = 0.44 if (v_est > 6.5 or lt > 0.04) else 0.52
        raw_steer = w_st * stanley_cmd + (1.0 - w_st) * pp_cmd
        steer = 0.72 * raw_steer + 0.28 * self.prev_steer

        steer, target_speed = _ego_safety_shield(
            ranges, angle_min, angle_inc, steer, target_speed, d, min_speed=1.8
        )
        self.prev_steer = steer
        self.prev_speed_cmd = 0.35 * target_speed + 0.65 * self.prev_speed_cmd
        return steer, target_speed
