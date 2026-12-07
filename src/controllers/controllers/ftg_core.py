#!/usr/bin/env python3
"""
Follow-the-Gap core algorithm (ROS-independent).

Uses ONLY the LiDAR scan and the measured forward speed -- no map, no
waypoints, no localisation. The same class is used by the ROS node
(gap_node.py) and by the headless benchmark (benchmark_lap.py).

Pipeline per scan:
  1. Preprocess   : NaN/inf cleanup, moving-average smoothing, horizon clip.
  2. Disparity ext: widen near edges at depth jumps by the car half-width.
  3. Safety bubble: blank beams around the closest obstacle.
  4. Max gap      : widest contiguous run of "free" beams.
  5. Goal point   : blend of deepest-plateau centroid and gap centre.
  6. Steering     : angle to goal point, low-pass filtered.
  7. Speed        : steering-based limit + kinematic braking-distance cap.
"""

import math
import numpy as np


class FollowTheGap:
    """Reactive LiDAR-only Follow-the-Gap controller."""

    def __init__(self, **overrides):
        """Initialize Follow-the-Gap parameters, smoothing kernel, and state."""
        # ---- Gap finding ----
        self.fov_deg = 180.0           # Active forward field of view (deg)
        self.max_lidar_dist = 15.0     # Horizon clip used for gap finding (m)
        self.min_gap_dist = 2.5        # Beam counts as free above this range (m)
        self.disparity_threshold = 0.4 # Depth jump that counts as an edge (m)
        self.car_width_margin = 0.38   # Half-width + clearance for disparity (m)
        self.bubble_radius = 0.456      # Safety bubble radius (m)
        self.bubble_trigger = 1.5      # Only apply bubble when obstacle is closer (m)
        self.deepest_weight = 0.65     # Goal: weight on deepest plateau vs gap centre
        self.plateau_ratio = 0.97      # Plateau = beams within this ratio of max depth
        # ---- Steering ----
        self.steer_gain = 0.8
        self.steer_alpha = 0.884         # Low-pass: weight on new command
        self.max_steering_angle = 0.4189
        # ---- Speed ----
        self.v_max = 17.3              # Top speed on straights (m/s)
        self.v_min = 4.7               # Minimum speed in hairpins (m/s)
        self.lat_accel = 11.3           # Allowed lateral accel for corner speed (m/s^2)
        self.wheelbase = 0.3302
        self.brake_decel = 7.05         # Deceleration assumed for braking cap (m/s^2)
        self.brake_margin = 1.75        # Distance kept free when braking (m)
        self.front_cone_deg = 3.0      # Half-width of forward clearance cone (deg)
        self.speed_scale = 1.0         # Global speed multiplier (lower to 0.9 if your PC lags)
        for k, v in overrides.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            setattr(self, k, v)
        self.smooth_kernel = np.ones(5, dtype=np.float32) / 5.0
        self.prev_steering = 0.0
        # Debug values from the last step (for HUD / telemetry)
        self.last_front = 0.0
        self.last_gap = None

    # ------------------------------------------------------------------
    def preprocess_lidar(self, ranges):
        """Clean NaNs/infs, smooth with a 5-tap moving average, and clip ranges."""
        """Clean invalid LiDAR readings, smooth noise, and clip to two horizons."""
        raw = np.asarray(ranges, dtype=np.float32)
        # Replace NaN/inf with safe finite values (0 m for NaN, 30 m for +inf)
        raw = np.nan_to_num(raw, nan=0.0, posinf=30.0, neginf=0.0)
        raw[raw < 0.0] = 0.0
        # 5-tap moving average reduces single-beam sensor noise
        smoothed = np.convolve(raw, self.smooth_kernel, mode='same')
        # long_ranges (up to 30 m) is used for forward braking distance;
        # proc_ranges (clipped to max_lidar_dist) is used for gap finding
        long_ranges = np.clip(smoothed, 0.0, 30.0)
        proc_ranges = np.clip(smoothed, 0.0, self.max_lidar_dist)
        return long_ranges, proc_ranges

    def apply_disparity_extender(self, r, min_i, max_i, angle_inc):
        """Widen near obstacle edges by the car's half-width so we don't clip corners."""
        # Non-cascading: detect jumps on the unmodified array `r`
        ext = np.copy(r)
        diffs = np.diff(r[min_i:max_i])
        jumps = np.flatnonzero(np.abs(diffs) > self.disparity_threshold) + min_i
        for i in jumps:
            if r[i] > r[i + 1]:          # Near edge is on the left (i+1)
                r_close = float(r[i + 1])
                if r_close > 0.05:
                    # Convert car half-width margin into number of LiDAR beams
                    n = int(math.atan2(self.car_width_margin, r_close) / angle_inc)
                    s = max(min_i, int(i) - n + 1)
                    ext[s:i + 1] = np.minimum(ext[s:i + 1], r_close)
            else:                         # Near edge is on the right (i)
                r_close = float(r[i])
                if r_close > 0.05:
                    n = int(math.atan2(self.car_width_margin, r_close) / angle_inc)
                    e = min(max_i, int(i) + 1 + n)
                    ext[i + 1:e] = np.minimum(ext[i + 1:e], r_close)
        return ext

    def apply_safety_bubble(self, r, min_i, max_i, angle_inc):
        """Zero out LiDAR beams around the closest obstacle within bubble_trigger."""
        """Zero out beams around the closest obstacle to force steering away from it."""
        out = np.copy(r)
        closest = min_i + int(np.argmin(out[min_i:max_i]))
        d = float(out[closest])
        if 0.05 < d < self.bubble_trigger:
            b = int(math.atan2(self.bubble_radius, d) / angle_inc)
            out[max(min_i, closest - b):min(max_i, closest + b + 1)] = 0.0
        return out

    def find_max_gap(self, r, min_i, max_i):
        """Find the widest contiguous sequence of free beams above min_gap_dist."""
        """Find the widest contiguous sequence of beams farther than min_gap_dist."""
        free = r[min_i:max_i] > self.min_gap_dist
        if not np.any(free):
            return None
        # Pad with False at both ends so every True run has a clear start and end
        padded = np.concatenate(([False], free, [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        starts, ends = changes[0::2], changes[1::2]
        k = int(np.argmax(ends - starts))
        return min_i + int(starts[k]), min_i + int(ends[k])

    def find_best_point(self, s, e, r):
        """Select the target beam index by blending deepest plateau and gap center."""
        """Pick the target beam by blending the deepest plateau and the gap center."""
        gap = r[s:e]
        deep = np.flatnonzero(gap >= self.plateau_ratio * float(np.max(gap)))
        deepest = s + float(np.mean(deep))
        centre = 0.5 * (s + e)
        w = self.deepest_weight
        return int(round(w * deepest + (1.0 - w) * centre))

    def calculate_speed(self, steering, front_dist):
        """Compute target speed from cornering lateral acceleration and braking distance."""
        """Compute safe speed from cornering curvature and forward braking distance."""
        # Corner speed from steering curvature: v = sqrt(a_lat / kappa)
        kappa = abs(math.tan(steering)) / self.wheelbase
        v_corner = math.sqrt(self.lat_accel / kappa) if kappa > 1e-4 else self.v_max
        # Braking cap: must be able to stop before the wall straight ahead
        v_brake = math.sqrt(2.0 * self.brake_decel * max(0.0, front_dist - self.brake_margin))
        v = min(self.v_max, v_corner, v_brake)
        return max(self.v_min, v) * self.speed_scale

    # ------------------------------------------------------------------
    def compute(self, ranges, angle_min, angle_inc):
        """Returns (steering_angle [rad], speed [m/s]) from one LiDAR scan."""
        n = len(ranges)
        centre = int(round(-angle_min / angle_inc))
        span = int(math.radians(self.fov_deg / 2.0) / angle_inc)
        min_i, max_i = max(0, centre - span), min(n - 1, centre + span)

        long_r, proc = self.preprocess_lidar(ranges)
        ext = self.apply_disparity_extender(proc, min_i, max_i, angle_inc)
        bub = self.apply_safety_bubble(ext, min_i, max_i, angle_inc)
        gap = self.find_max_gap(bub, min_i, max_i)
        self.last_gap = gap
        target = centre if gap is None else self.find_best_point(gap[0], gap[1], bub)

        raw = (target - centre) * angle_inc * self.steer_gain
        raw = float(np.clip(raw, -self.max_steering_angle, self.max_steering_angle))
        steer = (1.0 - self.steer_alpha) * self.prev_steering + self.steer_alpha * raw
        self.prev_steering = steer

        cone = max(1, int(math.radians(self.front_cone_deg) / angle_inc))
        front = float(np.min(long_r[centre - cone:centre + cone + 1]))
        self.last_front = front
        return steer, self.calculate_speed(steer, front)
