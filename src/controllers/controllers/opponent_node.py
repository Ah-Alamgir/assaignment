#!/usr/bin/env python3
"""
Multi-Opponent Controller Node for F1TENTH Circuit Zandvoort.
Drives the 4 opponent cars (opp_racecar_1 .. opp_racecar_4) smoothly inside
the track, avoiding all 5 shaped obstacles, walls, and other vehicles.
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped

from controllers.racing_controller import TrackMap, OpponentController


def _quat_to_yaw(q):
    """Convert a geometry_msgs/Quaternion into a 2D yaw angle (radians)."""
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class MultiOpponentNode(Node):
    """ROS 2 node that drives multiple opponent vehicles on Circuit Zandvoort."""

    def __init__(self, num_opps=4):
        """Initialize TrackMap, OpponentControllers, and ROS 2 topics for all opponents."""
        super().__init__('opponent_node')
        self.num_opps = num_opps
        self.track = TrackMap()

        # Slightly staggered speeds & alternating cruising lanes so opponents
        # stay cleanly separated and leave clear overtaking lanes for the main car.
        specs = [
            (3.5, -0.28),  # opp 1
            (3.6, +0.28),  # opp 2
            (3.7, -0.28),  # opp 3
            (3.8, +0.28),  # opp 4
        ]
        self.controllers = [
            OpponentController(
                self.track,
                car_id=i + 1,
                base_speed=specs[i % len(specs)][0],
                preferred_lane=specs[i % len(specs)][1],
            )
            for i in range(num_opps)
        ]

        self.ego_pose = None
        self.opp_poses = [None] * num_opps
        self.opp_scans = [None] * num_opps
        self.opp_scan_meta = [(-2.35, 4.7 / 1080.0)] * num_opps

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # Subscribe to ego odom so opponents never rear-end ego
        self.create_subscription(
            Odometry, '/ego_racecar/odom', self._ego_odom_cb, sensor_qos
        )

        self.drive_pubs = []
        for i in range(num_opps):
            idx = i + 1
            self.create_subscription(
                Odometry,
                f'/opp_racecar_{idx}/odom',
                lambda msg, k=i: self._opp_odom_cb(msg, k),
                sensor_qos,
            )
            self.create_subscription(
                LaserScan,
                f'/opp_scan_{idx}',
                lambda msg, k=i: self._opp_scan_cb(msg, k),
                sensor_qos,
            )
            self.drive_pubs.append(
                self.create_publisher(AckermannDriveStamped, f'/opp_drive_{idx}', 10)
            )

        # 100 Hz control timer matching gym_bridge physics step
        self.create_timer(0.01, self._control_step)
        self.get_logger().info(f'MultiOpponentNode ready: driving {num_opps} opponent cars.')

    def _ego_odom_cb(self, msg):
        """Store the ego vehicle's latest (x, y, yaw) pose."""
        p = msg.pose.pose.position
        self.ego_pose = (float(p.x), float(p.y), _quat_to_yaw(msg.pose.pose.orientation))

    def _opp_odom_cb(self, msg, k):
        """Store the k-th opponent vehicle's latest (x, y, yaw) pose."""
        p = msg.pose.pose.position
        self.opp_poses[k] = (float(p.x), float(p.y), _quat_to_yaw(msg.pose.pose.orientation))

    def _opp_scan_cb(self, msg, k):
        """Store the k-th opponent vehicle's latest LiDAR scan and angle metadata."""
        self.opp_scans[k] = msg.ranges
        self.opp_scan_meta[k] = (float(msg.angle_min), float(msg.angle_increment))

    def _control_step(self):
        """Compute and publish steering/speed commands for each opponent at 100 Hz."""
        """100 Hz control loop: compute and publish drive commands for each opponent."""
        stamp = self.get_clock().now().to_msg()
        for k in range(self.num_opps):
            pose = self.opp_poses[k]
            if pose is None:
                continue  # Skip until this opponent's first odometry message arrives

            # Collect poses of ego and all other opponents for collision avoidance
            others = []
            if self.ego_pose is not None:
                others.append(self.ego_pose)
            for j in range(self.num_opps):
                if j != k and self.opp_poses[j] is not None:
                    others.append(self.opp_poses[j])

            angle_min, angle_inc = self.opp_scan_meta[k]
            steer, speed = self.controllers[k].act(
                pose,
                self.opp_scans[k],
                other_poses=others,
                angle_min=angle_min,
                angle_inc=angle_inc,
            )

            # Publish AckermannDriveStamped command to /opp_drive_{k+1}
            msg = AckermannDriveStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = f'opp_racecar_{k + 1}/base_link'
            msg.drive.steering_angle = float(steer)
            msg.drive.speed = float(speed)
            self.drive_pubs[k].publish(msg)


def main(args=None):
    """Initialize ROS 2 and spin the MultiOpponentNode."""
    rclpy.init(args=args)
    node = MultiOpponentNode(num_opps=4)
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
