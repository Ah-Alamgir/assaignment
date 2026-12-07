#!/usr/bin/env python3
"""
purepursuit_node.py - Pure Pursuit Waypoint Tracking Node.

Tracks a precomputed path of waypoints by finding a lookahead goal point,
transforming it into the vehicle's local frame, and computing the steering
angle required to follow the arc to that point. (Lab template)
"""
import rclpy
from rclpy.node import Node

import numpy as np
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped, AckermannDrive
# TODO CHECK: include needed ROS msg type headers and libraries

class PurePursuit(Node):
    """ 
    Implement Pure Pursuit on the car
    This is just a template, you are free to implement your own node!
    """
    def __init__(self):
        """Initialize the PurePursuit node, subscribers, and publishers."""
        super().__init__('pure_pursuit_node')
        # TODO: create ROS subscribers and publishers

    def pose_callback(self, pose_msg):
        """Find the lookahead waypoint, transform to vehicle frame, and publish steering."""
        pass
        # TODO: find the current waypoint to track using methods mentioned in lecture

        # TODO: transform goal point to vehicle frame of reference

        # TODO: calculate curvature/steering angle

        # TODO: publish drive message, don't forget to limit the steering angle.

def main(args=None):
    """Initialize ROS 2 and spin the PurePursuit node."""
    rclpy.init(args=args)
    print("PurePursuit Initialized")
    pure_pursuit_node = PurePursuit()
    rclpy.spin(pure_pursuit_node)

    pure_pursuit_node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
