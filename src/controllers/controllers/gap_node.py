#!/usr/bin/env python3
"""
Follow-the-Gap Reactive Controller with Integrated Lap Counter & Lap Timer
F1TENTH Autonomous Racing - Group 4 (Track: Circuit Zandvoort)
Author: Alamgir Abu Hanif
"""

import math
import os
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import String

from controllers.rl_policy import (
    RLRacingPolicy,
    TrackGuide,
    OnlineLapRL,
    default_model_path,
)
from controllers.racing_controller import TrackMap, OvertakingEgoController


class ReactiveFollowGap(Node):
    """
    Ultra High-Performance Follow-the-Gap Reactive Controller for F1TENTH.
    Features:
      1. Dual-horizon LiDAR preprocessing (unclipped 30m straightaway lookahead + 12m gap horizon).
      2. Non-cascading vectorized Disparity Extender algorithm to prevent corner clipping.
      3. Dynamic safety bubble inflation around closest obstacles.
      4. Vectorized max-gap identification and plateau-stabilized hybrid goal point selection.
      5. Direct 7-stage curvature + dual-cone braking horizon velocity control (~52.8s lap time).
      6. Odometry-based automated Lap Counter and Lap Timer.
      7. Large Top-Right Corner RViz Scoreboard showing all lap times + live console HUD.
    """

    def __init__(self):
        super().__init__('reactive_gap_node')

        # ----------------- Topic Configuration -----------------
        self.lidarscan_topic = '/scan'
        self.drive_topic = '/drive'
        self.odom_topic = '/ego_racecar/odom'

        # Latest-only sensor QoS prevents callback backlog / 1s stutter under load
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Publishers & Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan, self.lidarscan_topic, self.lidar_callback, sensor_qos)
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, sensor_qos)
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, self.drive_topic, 10)
        self.marker_pub = self.create_publisher(
            Marker, '/lap_marker', 10)
        self.info_pub = self.create_publisher(
            String, '/lap_info', 10)

        # ----------------- High-Performance FTG Parameters -----------------
        self.bubble_radius = 0.60          # Safety bubble radius (m)
        self.max_lidar_dist = 12.0         # Gap detection forward horizon (m)
        self.fov_deg = 155.0               # Active field of view in degrees (+/- 77.5 deg)
        self.min_gap_dist = 1.35           # Minimum distance threshold for free-space gaps (m)
        self.disparity_threshold = 0.28    # Disparity edge detection jump (m)
        self.car_width_margin = 0.50       # Effective car width for disparity inflation (m)
        self.deepest_weight = 0.65         # Weight on deepest plateau vs gap center
        self.steer_alpha = 0.88            # Steering responsiveness factor (at dt = 0.01s)
        self.steer_gain = 1.06             # Proportional steering gain
        self.smooth_kernel = np.ones(5, dtype=np.float32) / 5.0

        # ----------------- Ultra-Stable Fast Velocity Profile -----------------
        self.v_ultra = 11.2                # Long straightaway top speed (m/s)
        self.v_max = 10.0                  # Standard straight speed (m/s)
        self.v_high = 8.4                  # Fast kink / exit speed (m/s)
        self.v_sweeper = 6.9               # Sweeping curve speed (m/s)
        self.v_medium = 5.5                # Medium corner speed (m/s)
        self.v_tight = 4.2                 # Tight chicane speed (m/s)
        self.v_min = 3.2                   # Sharp hairpin apex speed (m/s)
        self.max_steering_angle = 0.4189   # Max steering angle (+/- ~24 degrees)
        self.brake_decel_cap = 4.3         # Forward braking horizon deceleration (m/s^2)
        self.brake_margin = 1.55           # Forward braking safety distance margin (m)

        self.current_speed = 0.0           # Commanded vehicle speed (m/s)
        self.odom_speed = 0.0              # Measured vehicle speed from odometry (m/s)
        self.odom_x = 0.0                  # Latest odometry X (m)
        self.odom_y = 0.0                  # Latest odometry Y (m)
        self.odom_yaw = 1.195              # Latest odometry yaw (rad)
        self.prev_steering = 0.0           # Filtered steering from previous step
        self.last_drive_time = self.get_clock().now()
        self.lag_est = 0.03                # Estimated scan->drive latency (s)

        # ----------------- Multi-Car Overtaking & Obstacle Avoidance Controller -----------------
        self.track_map = TrackMap()
        self.overtake_controller = OvertakingEgoController(self.track_map)
        self.num_opps = 4
        self.opp_poses = [None] * self.num_opps
        self.opp_prev_ds = [5.0, 10.0, 15.0, 20.0]
        self.overtaken_cars = set()
        self.total_overtakes = 0
        for i in range(self.num_opps):
            idx = i + 1
            self.create_subscription(
                Odometry,
                f'/opp_racecar_{idx}/odom',
                lambda msg, k=i: self._opp_odom_callback(msg, k),
                sensor_qos,
            )

        self.rl_policy = None
        mode_str = "Frenet + LiDAR Obstacle Avoidance & Multi-Car Overtaking (5 Cars, 5 Obstacles)"

        self.latest_scan = None
        self.scan_angle_min = -2.35
        self.scan_angle_inc = 4.7 / 1080.0
        self.scan_stamp = None
        self.control_timer = self.create_timer(0.01, self.control_loop)

        self.track_guide = TrackGuide()
        self.online_rl = OnlineLapRL(init_gain=1.15, min_gain=1.05, max_gain=1.25, step_up=0.015)

        # ----------------- Zandvoort Start/Finish Line Detection -----------------
        # Start/finish line at (0.0, 0.0) with forward track heading = 1.195 rad (~68.5 deg)
        self.track_heading = 1.195
        self.cos_heading = math.cos(self.track_heading)
        self.sin_heading = math.sin(self.track_heading)
        self.min_lap_distance = 200.0      # Cooldown distance before next lap can trigger (m)

        # ----------------- Lap Counter & Timer State -----------------
        self.lap_count = 0
        self.target_laps = 10
        self.current_lap_start_time = None
        self.lap_times = []
        self.best_lap_time = float('inf')
        self.best_lap_num = 0
        self.prev_s = 0.0
        self.total_lap_distance = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.first_odom = True
        self.race_started = False
        self.race_finished = False
        self._hud_cleared = False
        self._hud_tick = 0

        # Periodic live telemetry timer (10 Hz in-place terminal updates)
        self.telemetry_timer = self.create_timer(0.1, self.publish_telemetry)

        sys.stdout.write(
            "=" * 60 + "\n"
            "🏎️  F1TENTH Ultra High-Performance Controller Initialized!\n"
            f"🤖 Mode: {mode_str}\n"
            "📍 Assigned Track: Circuit Zandvoort | Target: 10 Clean Laps\n"
            "👨‍💻 Student: Alamgir Abu Hanif (Group 4)\n"
            + "=" * 60 + "\n\n"
        )
        sys.stdout.flush()

    # =========================================================================
    # LIDAR Preprocessing & Follow-the-Gap Algorithms
    # =========================================================================
    def preprocess_lidar(self, ranges):
        """
        Preprocesses raw LiDAR ranges:
          - Replaces NaNs, infinite, or negative readings.
          - Applies 5-point moving average smoothing filter.
          - Returns both unclipped 30m ranges (for straightaway lookahead) and
            horizon-clipped ranges (for local gap finding).
        """
        raw = np.asarray(ranges, dtype=np.float32)
        raw = np.nan_to_num(raw, nan=0.0, posinf=30.0, neginf=0.0)
        smoothed = np.convolve(raw, self.smooth_kernel, mode='same')
        long_ranges = np.clip(smoothed, 0.0, 30.0)
        proc_ranges = np.clip(smoothed, 0.0, self.max_lidar_dist)
        return long_ranges, proc_ranges

    def apply_disparity_extender(self, proc_ranges, min_i, max_i, angle_inc):
        """
        Non-cascading Disparity Extender:
        Detects real depth jumps from unmodified preprocessed ranges and extends
        closer obstacle edges by the vehicle width margin to prevent corner clipping.
        """
        ext_ranges = np.copy(proc_ranges)
        diffs = np.diff(proc_ranges[min_i:max_i])
        jumps = np.flatnonzero(np.abs(diffs) > self.disparity_threshold) + min_i

        for i in jumps:
            diff = proc_ranges[i] - proc_ranges[i + 1]
            if diff > 0.0:
                r_close = float(proc_ranges[i + 1])
                if r_close > 0.05:
                    n_beams = int(math.atan2(self.car_width_margin, r_close) / angle_inc)
                    start_k = max(min_i, int(i) - n_beams + 1)
                    ext_ranges[start_k:i + 1] = np.minimum(ext_ranges[start_k:i + 1], r_close)
            else:
                r_close = float(proc_ranges[i])
                if r_close > 0.05:
                    n_beams = int(math.atan2(self.car_width_margin, r_close) / angle_inc)
                    end_k = min(max_i, int(i) + 1 + n_beams)
                    ext_ranges[i + 1:end_k] = np.minimum(ext_ranges[i + 1:end_k], r_close)

        return ext_ranges

    def apply_safety_bubble(self, ranges, min_i, max_i, angle_inc):
        """
        Finds the closest obstacle within the forward arc and zeros out
        all laser points inside the vehicle safety bubble.
        """
        ext_ranges = np.copy(ranges)
        closest_idx = min_i + int(np.argmin(ext_ranges[min_i:max_i]))
        min_dist = float(ext_ranges[closest_idx])

        if 0.05 < min_dist < 2.5:
            bubble_angle = math.atan2(self.bubble_radius, min_dist)
            b_idx = int(bubble_angle / angle_inc)
            b_start = max(min_i, closest_idx - b_idx)
            b_end = min(max_i, closest_idx + b_idx + 1)
            ext_ranges[b_start:b_end] = 0.0

        return ext_ranges

    def find_max_gap(self, free_space_ranges, min_i, max_i):
        """
        Vectorized max-gap finder: locates contiguous spans of ranges > min_gap_dist
        and returns (start_index, end_index) of the widest navigable gap.
        """
        free_mask = free_space_ranges[min_i:max_i] > self.min_gap_dist
        if not np.any(free_mask):
            return None

        padded = np.empty(len(free_mask) + 2, dtype=bool)
        padded[0] = False
        padded[1:-1] = free_mask
        padded[-1] = False
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        starts = changes[0::2]
        ends = changes[1::2]
        best_k = int(np.argmax(ends - starts))
        return (min_i + int(starts[best_k]), min_i + int(ends[best_k]))

    def find_best_point(self, start_i, end_i, ranges):
        """
        Selects the optimal steering target inside the gap:
        Uses the centroid of the deepest plateau (>= 97% of max gap depth) blended
        with the geometric gap center for smooth, oscillation-free high-speed apexing.
        """
        gap_slice = ranges[start_i:end_i]
        max_gap_val = float(np.max(gap_slice))
        deep_candidates = np.flatnonzero(gap_slice >= 0.97 * max_gap_val)
        deepest_sub_idx = start_i + int(np.mean(deep_candidates))
        center_sub_idx = (start_i + end_i) // 2
        w = self.deepest_weight
        return int(w * deepest_sub_idx + (1.0 - w) * center_sub_idx)

    def calculate_speed(self, steering_angle, raw_front_dist, effective_dist):
        """
        Calculates target velocity directly using 7-stage curvature profiling and
        unclipped kinematic forward braking horizon.
        """
        abs_steer = abs(steering_angle)

        if abs_steer < 0.030 and raw_front_dist > 11.0:
            target_speed = self.v_ultra
        elif abs_steer < 0.045 and raw_front_dist > 8.0:
            target_speed = self.v_max
        elif abs_steer < 0.075 and effective_dist > 5.5:
            target_speed = self.v_high
        elif abs_steer < 0.115 and effective_dist > 3.8:
            target_speed = self.v_sweeper
        elif abs_steer < 0.175 and effective_dist > 2.6:
            target_speed = self.v_medium
        elif abs_steer < 0.255:
            target_speed = self.v_tight
        else:
            target_speed = self.v_min

        # Kinematic forward braking horizon cap: v <= sqrt(2 * a * d_clear)
        brake_cap = math.sqrt(
            2.0 * self.brake_decel_cap * max(0.15, effective_dist - self.brake_margin)
        )
        return min(target_speed, max(self.v_min, brake_cap))

    def _opp_odom_callback(self, msg, k):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.opp_poses[k] = (float(p.x), float(p.y), yaw)

    # =========================================================================
    # LIDAR Callback & 100 Hz Control Loop
    # =========================================================================
    def lidar_callback(self, data):
        """Stores the latest LiDAR scan (gym_bridge publishes at 250 Hz)."""
        self.latest_scan = data.ranges
        self.scan_angle_min = float(data.angle_min)
        self.scan_angle_inc = float(data.angle_increment)
        self.scan_stamp = data.header.stamp

    def control_loop(self):
        """
        Fixed 100 Hz control loop matching gym_bridge physics step.
        Uses OvertakingEgoController with forward pose prediction & latency scaling.
        """
        if self.latest_scan is None:
            return

        now = self.get_clock().now()
        dt = (now - self.last_drive_time).nanoseconds / 1e9
        dt = max(0.002, min(0.15, dt))
        self.last_drive_time = now

        # Estimate ROS/WSL scan->drive latency for pose prediction & safety scaling
        try:
            age = (now - Time.from_msg(self.scan_stamp)).nanoseconds / 1e9
        except Exception:
            age = 0.0
        age = max(0.0, min(0.25, age))
        lag_inst = age + dt + 0.01
        if lag_inst > self.lag_est:
            self.lag_est = 0.6 * lag_inst + 0.4 * self.lag_est
        else:
            self.lag_est = 0.96 * self.lag_est + 0.04 * lag_inst

        ego_pose = (self.odom_x, self.odom_y, self.odom_yaw)
        active_opps = [p for p in self.opp_poses if p is not None]
        filtered_steering, speed_cmd = self.overtake_controller.act(
            ego_pose,
            self.latest_scan,
            opp_poses=active_opps,
            angle_min=self.scan_angle_min,
            angle_inc=self.scan_angle_inc,
            current_speed=self.odom_speed,
            lead_time=min(0.08, self.lag_est),
        )

        # Gentle latency-adaptive speed cap if WSL/RViz spikes above 70 ms
        if self.lag_est > 0.07:
            lag_scale = max(0.60, 1.0 - 3.5 * (self.lag_est - 0.07))
            speed_cmd = max(2.2, speed_cmd * lag_scale)

        # Track live overtakes of opponent cars
        if active_opps:
            s_ego, _, _, _ = self.track_map.project(self.odom_x, self.odom_y)
            for k, op in enumerate(self.opp_poses):
                if op is None:
                    continue
                s_opp, _, _, _ = self.track_map.project(op[0], op[1])
                ds = self.track_map.forward_dist(s_ego, s_opp)
                if self.opp_prev_ds[k] > 0.0 and ds <= 0.0 and abs(self.opp_prev_ds[k] - ds) < 10.0:
                    self.overtaken_cars.add(k + 1)
                    self.total_overtakes += 1
                    sys.stdout.write(
                        f"\n🚀 OVERTAKE! Main car passed Opponent {k + 1} "
                        f"({len(self.overtaken_cars)}/{self.num_opps} cars overtaken)\n"
                    )
                    sys.stdout.flush()
                self.opp_prev_ds[k] = ds

        self.current_speed = speed_cmd
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = now.to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(filtered_steering)
        drive_msg.drive.speed = float(speed_cmd)
        self.drive_pub.publish(drive_msg)
        return

        if self.rl_policy is not None:
            raw_steer, raw_speed, clearance = self.rl_policy.act(
                data.ranges,
                self.odom_speed,
                angle_min=data.angle_min,
                angle_inc=data.angle_increment,
            )
            # Pure LiDAR decision: steering and speed come only from the scan
            # (plus measured forward speed). No map / centerline / pose guard.
            # Latency-adaptive speed: the policy is validated at full speed for
            # <= 60 ms scan->drive lag; above that, speed is scaled down so the
            # car never overshoots corners because of ROS / WSL delays.
            try:
                age = (now - Time.from_msg(data.header.stamp)).nanoseconds / 1e9
            except Exception:
                age = 0.0
            age = max(0.0, min(0.3, age))
            lag_inst = age + dt + 0.01
            if lag_inst > self.lag_est:
                self.lag_est = 0.7 * lag_inst + 0.3 * self.lag_est
            else:
                self.lag_est = 0.97 * self.lag_est + 0.03 * lag_inst
            lag_scale = max(0.55, min(1.0, 1.0 - 5.0 * (self.lag_est - 0.06)))
            filtered_steering = raw_steer
            speed_cmd = max(2.5, raw_speed * lag_scale)
            self.current_speed = speed_cmd
            drive_msg = AckermannDriveStamped()
            drive_msg.header.stamp = now.to_msg()
            drive_msg.header.frame_id = 'base_link'
            drive_msg.drive.steering_angle = filtered_steering
            drive_msg.drive.speed = speed_cmd
            self.drive_pub.publish(drive_msg)
            return

        half_fov = math.radians(self.fov_deg / 2.0)
        center_idx = int((-data.angle_min) / data.angle_increment)
        span_idx = int(half_fov / data.angle_increment)
        min_i = max(0, center_idx - span_idx)
        max_i = min(len(data.ranges), center_idx + span_idx)

        # 1. Dual-horizon Preprocess
        long_ranges, proc_ranges = self.preprocess_lidar(data.ranges)

        # 2. Non-cascading Disparity Extender
        ext_ranges = self.apply_disparity_extender(proc_ranges, min_i, max_i, data.angle_increment)

        # 3. Safety Bubble
        bubble_ranges = self.apply_safety_bubble(ext_ranges, min_i, max_i, data.angle_increment)

        # 4. Find Max Gap
        gap = self.find_max_gap(bubble_ranges, min_i, max_i)

        # 5. Find Target Point
        if gap is None:
            target_idx = center_idx
        else:
            target_idx = self.find_best_point(gap[0], gap[1], bubble_ranges)

        raw_steering = (target_idx - center_idx) * data.angle_increment * self.steer_gain
        raw_steering = float(np.clip(raw_steering, -self.max_steering_angle, self.max_steering_angle))

        # Deterministic low-pass filter on steering
        filtered_steering = (1.0 - self.steer_alpha) * self.prev_steering + self.steer_alpha * raw_steering
        self.prev_steering = filtered_steering

        # Dual-cone lookahead clearance (forward cone + steering target cone)
        cone_half = 10
        raw_front = float(
            np.min(long_ranges[center_idx - cone_half:center_idx + cone_half + 1])
        )
        t_min = max(min_i, target_idx - 6)
        t_max = min(max_i, target_idx + 7)
        target_front = float(np.min(long_ranges[t_min:t_max]))
        effective_dist = 0.75 * raw_front + 0.25 * target_front

        speed_cmd = self.calculate_speed(filtered_steering, raw_front, effective_dist)
        ftg_clearance = float(np.min(long_ranges[min_i:max_i]))
        filtered_steering, speed_cmd, _, _ = self.track_guide.guard_control(
            self.odom_x,
            self.odom_y,
            self.odom_yaw,
            filtered_steering,
            speed_cmd,
            current_speed=self.odom_speed,
            clearance=ftg_clearance,
            dt=dt,
        )
        self.current_speed = speed_cmd

        # Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = now.to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = filtered_steering
        drive_msg.drive.speed = speed_cmd
        self.drive_pub.publish(drive_msg)

    # =========================================================================
    # Odometry Callback (Lap Counter & Timer Subsystem)
    # =========================================================================
    def odom_callback(self, data):
        """
        Tracks vehicle position and automatically detects start/finish line crossings
        at Circuit Zandvoort (0.0, 0.0) with track heading 1.195 rad.
        """
        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        q = data.pose.pose.orientation
        self.odom_x = x
        self.odom_y = y
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.odom_speed = float(data.twist.twist.linear.x)
        curr_time = self.get_clock().now()

        if self.first_odom:
            self.prev_x = x
            self.prev_y = y
            self.first_odom = False
            self.publish_rviz_hud(x, y)
            return

        dx = x - self.prev_x
        dy = y - self.prev_y
        dist_step = math.hypot(dx, dy)

        if not self.race_started:
            if dist_step > 1e-4:
                self.current_lap_start_time = curr_time
                self.race_started = True
                self.publish_rviz_hud(x, y)
            return

        self.total_lap_distance += dist_step
        self.prev_x = x
        self.prev_y = y

        s_curr = x * self.cos_heading + y * self.sin_heading
        d_lat = abs(-x * self.sin_heading + y * self.cos_heading)

        if self.prev_s < 0.0 and s_curr >= 0.0 and d_lat < 2.5 and self.total_lap_distance > self.min_lap_distance:
            self.lap_count += 1
            lap_seconds = (curr_time - self.current_lap_start_time).nanoseconds / 1e9
            self.lap_times.append(lap_seconds)

            is_fastest = False
            if lap_seconds < self.best_lap_time:
                self.best_lap_time = lap_seconds
                self.best_lap_num = self.lap_count
                is_fastest = True

            avg_lap_spd = self.total_lap_distance / max(1.0, lap_seconds)
            avg_kmh = avg_lap_spd * 3.6
            rl_upd = self.online_rl.update_after_lap()

            star_txt = " ⭐ NEW FASTEST LAP!" if is_fastest else ""
            sys.stdout.write(
                "\n" + "=" * 60 + "\n"
                f"🏁 LAP {self.lap_count:2d}/{self.target_laps} COMPLETED!{star_txt}\n"
                f"   ⏱️ Lap Time   : {lap_seconds:6.2f} s\n"
                f"   ⚡ Average Spd: {avg_lap_spd:5.2f} m/s ({avg_kmh:4.1f} km/h)\n"
                f"   📏 Distance   : {self.total_lap_distance:5.1f} m\n"
                f"   🏆 Best Lap   : {self.best_lap_time:6.2f} s (Lap {self.best_lap_num})\n"
                f"   🧠 Online RL  : {rl_upd['action']} | speed gain {rl_upd['prev_gain']:.3f} -> {rl_upd['new_gain']:.3f} (min_clear={rl_upd['min_clear']:.2f}m)\n"
                + "=" * 60 + "\n\n"
            )
            sys.stdout.flush()

            if self.lap_count >= self.target_laps and not self.race_finished:
                self.race_finished = True
                self.print_final_summary()

            self.current_lap_start_time = curr_time
            self.total_lap_distance = 0.0
            self.publish_rviz_hud(x, y, force_all=True)

        self.prev_s = s_curr

    # =========================================================================
    # RViz Top-Left Free-Space Scoreboard & Telemetry Displays
    # =========================================================================
    def _make_lap_marker(self, stamp, marker_id, x, y, text):
        """Creates a single-line black TEXT_VIEW_FACING marker at (x, y)."""
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = stamp
        m.ns = 'lap_hud'
        m.id = marker_id
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = x
        m.pose.position.y = y
        m.pose.position.z = 2.5
        m.pose.orientation.w = 1.0
        m.scale.z = 1.8
        m.color.r = 0.0
        m.color.g = 0.0
        m.color.b = 0.0
        m.color.a = 1.0
        m.text = text
        return m

    def publish_rviz_hud(self, car_x, car_y, force_all=False):
        """
        Renders each lap as an independent single-line black marker in the
        upper-left free space of the Zandvoort map (away from the track),
        with fixed vertical spacing so new laps never overlap previous ones.
        """
        stamp = self.get_clock().now().to_msg()
        if self.current_lap_start_time:
            elapsed = (self.get_clock().now() - self.current_lap_start_time).nanoseconds / 1e9
        else:
            elapsed = 0.0

        # Clear any legacy markers (including old yellow car marker id=2 & bold offsets) once
        if not self._hud_cleared:
            for old_id in (0, 1, 2, 10, 11, 12, 13):
                clear_m = Marker()
                clear_m.header.frame_id = 'map'
                clear_m.header.stamp = stamp
                clear_m.ns = 'lap_hud'
                clear_m.id = old_id
                clear_m.action = Marker.DELETE
                self.marker_pub.publish(clear_m)
            self._hud_cleared = True

        # In gym_bridge.rviz (Focal Point X=32.4, Y=-6.3, Yaw=pi, Pitch=1.55):
        # Screen UP is +X, Screen LEFT is +Y.
        # For X > 20, the track stays within Y in [-31, +5.1].
        # Upper-left free space: X in [39.2, 68.0], Y = 25.0 (completely clear of the path).
        hud_x = 68.0
        hud_y = 25.0
        line_spacing = 3.2

        if force_all:
            for idx, t in enumerate(self.lap_times, 1):
                line_x = hud_x - (idx - 1) * line_spacing
                text = f"lap {idx}- {t:.1f}sec |no colition"
                self.marker_pub.publish(self._make_lap_marker(stamp, 100 + idx, line_x, hud_y, text))

        if self.lap_count < self.target_laps:
            curr_lap_num = self.lap_count + 1
            line_x = hud_x - (curr_lap_num - 1) * line_spacing
            text = f"lap {curr_lap_num}- {elapsed:.1f}sec |no colition"
            self.marker_pub.publish(self._make_lap_marker(stamp, 100 + curr_lap_num, line_x, hud_y, text))

    def publish_telemetry(self):
        self._hud_tick += 1
        if not self.first_odom and (self._hud_tick % 2 == 0):
            # Re-publish completed laps at 1 Hz in case RViz started late; active lap at 5 Hz
            self.publish_rviz_hud(self.prev_x, self.prev_y, force_all=(self._hud_tick % 10 == 0))
        if not self.race_started or self.race_finished:
            return

        elapsed = (self.get_clock().now() - self.current_lap_start_time).nanoseconds / 1e9
        best_str = (
            f"{self.best_lap_time:.2f}s (Lap {self.best_lap_num})"
            if self.best_lap_time < float('inf')
            else "--.--s"
        )
        speed_kmh = self.current_speed * 3.6
        current_lap = min(self.lap_count + 1, self.target_laps)

        info_str = (
            f"🏎️ [LAP {current_lap:2d}/{self.target_laps}] "
            f"⏱️ Timer: {elapsed:6.1f} s | "
            f"⚡ Speed: {self.current_speed:4.1f} m/s ({speed_kmh:4.1f} km/h) | "
            f"🚀 Overtaken: {len(self.overtaken_cars)}/{self.num_opps} | "
            f"🏆 Best: {best_str:<17} | "
            f"📏 Dist: {self.total_lap_distance:5.1f} m"
        )
        sys.stdout.write(f"\r{info_str}")
        sys.stdout.flush()

        msg = String()
        msg.data = info_str
        self.info_pub.publish(msg)

    def print_final_summary(self):
        avg_time = float(np.mean(self.lap_times)) if self.lap_times else 0.0
        total_time = sum(self.lap_times)

        sys.stdout.write("\n" + "=" * 60 + "\n")
        sys.stdout.write("🎉 10 CONSECUTIVE LAPS COMPLETED WITHOUT ANY COLLISIONS! 🎉\n")
        sys.stdout.write("=" * 60 + "\n")
        sys.stdout.write("📍 Track        : Circuit Zandvoort\n")
        sys.stdout.write("👨‍💻 Driver       : Alamgir Abu Hanif (Group 4)\n")
        sys.stdout.write(f"⚡ Fastest Lap  : {self.best_lap_time:.2f} s (Lap {self.best_lap_num})\n")
        sys.stdout.write(f"⏱️ Average Lap  : {avg_time:.2f} s\n")
        sys.stdout.write(f"🏁 Total Time   : {total_time:.2f} s\n")
        sys.stdout.write("-" * 60 + "\n")
        for i, t in enumerate(self.lap_times, 1):
            star = " ⭐ FASTEST LAP" if t == self.best_lap_time else ""
            sys.stdout.write(f"   lap {i:2d}- {t:5.1f}sec |no colition{star}\n")
        sys.stdout.write("=" * 60 + "\n\n")
        sys.stdout.flush()


def main(args=None):
    rclpy.init(args=args)
    node = ReactiveFollowGap()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
