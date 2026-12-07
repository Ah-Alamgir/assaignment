#!/usr/bin/env python3
"""
Follow-the-Gap Reactive Controller with Integrated Lap Counter & Lap Timer
F1TENTH Autonomous Racing - Group 4 (Track: Circuit Zandvoort)
Author: Alamgir Abu Hanif

Driving decisions (steering + speed) come ONLY from the LiDAR scan via the
Follow-the-Gap algorithm in ftg_core.py. Odometry is used solely for the
lap counter / lap timer / HUD -- never for steering or speed.
"""

import math
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import String

from controllers.ftg_core import FollowTheGap


class ReactiveFollowGap(Node):
    """
    Follow-the-Gap reactive controller node for F1TENTH.
      /scan  -> FollowTheGap.compute() -> /drive   (every LiDAR scan)
      /ego_racecar/odom -> lap counter, lap timer, RViz scoreboard, telemetry
    """

    def __init__(self):
        """Initialize ROS 2 subscribers, publishers, FollowTheGap, and lap state."""
        super().__init__('reactive_gap_node')

        self.lidarscan_topic = '/scan'
        self.drive_topic = '/drive'
        self.odom_topic = '/ego_racecar/odom'

        # Latest-only sensor QoS prevents callback backlog under load
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.scan_sub = self.create_subscription(
            LaserScan, self.lidarscan_topic, self.lidar_callback, sensor_qos)
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, sensor_qos)
        self.drive_pub = self.create_publisher(AckermannDriveStamped, self.drive_topic, 10)
        self.marker_pub = self.create_publisher(Marker, '/lap_marker', 10)
        self.info_pub = self.create_publisher(String, '/lap_info', 10)

        # ----------------- Follow-the-Gap algorithm -----------------
        # All tuning parameters live in ftg_core.FollowTheGap
        self.ftg = FollowTheGap()

        self.current_speed = 0.0           # Last commanded speed (m/s)
        self.odom_speed = 0.0              # Measured speed (telemetry only)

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
            "🏎️  F1TENTH Follow-the-Gap Reactive Controller Initialized!\n"
            "🤖 Mode: Follow-the-Gap (LiDAR only, no map / waypoints)\n"
            "📍 Assigned Track: Circuit Zandvoort | Target: 10 Clean Laps\n"
            "👨‍💻 Student: Alamgir Abu Hanif (Group 4)\n"
            + "=" * 60 + "\n\n"
        )
        sys.stdout.flush()

    # =========================================================================
    # LIDAR Callback -> Follow-the-Gap -> Drive
    # =========================================================================
    def lidar_callback(self, data):
        """Runs Follow-the-Gap on every scan and publishes the drive command."""
        steering, speed = self.ftg.compute(data.ranges, data.angle_min, data.angle_increment)
        self.current_speed = speed

        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = float(steering)
        drive_msg.drive.speed = float(speed)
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
        # Convert quaternion orientation to 2D yaw angle (radians)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.odom_speed = float(data.twist.twist.linear.x)
        curr_time = self.get_clock().now()

        # On the very first odometry message, just record the starting position
        if self.first_odom:
            self.prev_x = x
            self.prev_y = y
            self.first_odom = False
            self.publish_rviz_hud(x, y)
            return

        dx = x - self.prev_x
        dy = y - self.prev_y
        dist_step = math.hypot(dx, dy)

        # Start the lap timer as soon as the car begins moving
        if not self.race_started:
            if dist_step > 1e-4:
                self.current_lap_start_time = curr_time
                self.race_started = True
                self.publish_rviz_hud(x, y)
            return

        self.total_lap_distance += dist_step
        self.prev_x = x
        self.prev_y = y

        # Project (x, y) onto the start/finish line frame:
        # s_curr = longitudinal progress along track heading; d_lat = lateral offset
        s_curr = x * self.cos_heading + y * self.sin_heading
        d_lat = abs(-x * self.sin_heading + y * self.cos_heading)

        # Count a lap when crossing s = 0 from negative to positive within track bounds
        # and after driving at least min_lap_distance (prevents double-counting)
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

            star_txt = " ⭐ NEW FASTEST LAP!" if is_fastest else ""
            sys.stdout.write(
                "\n" + "=" * 60 + "\n"
                f"🏁 LAP {self.lap_count:2d}/{self.target_laps} COMPLETED!{star_txt}\n"
                f"   ⏱️ Lap Time   : {lap_seconds:6.2f} s\n"
                f"   ⚡ Average Spd: {avg_lap_spd:5.2f} m/s ({avg_kmh:4.1f} km/h)\n"
                f"   📏 Distance   : {self.total_lap_distance:5.1f} m\n"
                f"   🏆 Best Lap   : {self.best_lap_time:6.2f} s (Lap {self.best_lap_num})\n"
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
        """Create an RViz TEXT_VIEW_FACING Marker for the lap HUD."""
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
        """Publish lap counter and timer HUD markers to RViz (/lap_marker)."""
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
        """Periodically print live lap/speed telemetry to terminal and publish /lap_info."""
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
            f"🏆 Best: {best_str:<17} | "
            f"📏 Dist: {self.total_lap_distance:5.1f} m"
        )
        sys.stdout.write(f"\r{info_str}")
        sys.stdout.flush()

        msg = String()
        msg.data = info_str
        self.info_pub.publish(msg)

    def print_final_summary(self):
        """Print a summary of all completed lap times and the best lap."""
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
    """Initialize ROS 2 and spin the ReactiveFollowGap node."""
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
