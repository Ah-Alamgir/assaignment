# MIT License
# Copyright (c) 2020 Hongrui Zheng

import json
import os
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import (
    PoseStamped,
    PoseWithCovarianceStamped,
    Twist,
    TransformStamped,
    Transform,
    Point,
)
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster
import sys
for _p in ['/home/hanif/project/f1tenth_gym/gym', '/home/hanif/Assaignment/f1tenth_gym/gym']:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import gym
import numpy as np
from transforms3d import euler


class GymBridge(Node):
    def __init__(self):
        super().__init__('gym_bridge')

        self.declare_parameter('ego_namespace', 'ego_racecar')
        self.declare_parameter('ego_odom_topic', 'odom')
        self.declare_parameter('ego_opp_odom_topic', 'opp_odom')
        self.declare_parameter('ego_scan_topic', 'scan')
        self.declare_parameter('ego_drive_topic', 'drive')

        self.declare_parameter('opp_namespace', 'opp_racecar')
        self.declare_parameter('opp_odom_topic', 'odom')
        self.declare_parameter('opp_ego_odom_topic', 'opp_odom')
        self.declare_parameter('opp_scan_topic', 'opp_scan')
        self.declare_parameter('opp_drive_topic', 'opp_drive')

        self.declare_parameter('scan_distance_to_base_link', 0.0)
        self.declare_parameter('scan_fov', 4.7)
        self.declare_parameter('scan_beams', 1080)

        self.declare_parameter('map_path', '')
        self.declare_parameter('map_img_ext', '.png')

        self.declare_parameter('num_agent', 1)

        self.declare_parameter('sx', 0.0)
        self.declare_parameter('sy', 0.0)
        self.declare_parameter('stheta', 0.0)

        # Support up to 9 opponent cars (10 agents total)
        for k in range(1, 10):
            self.declare_parameter(f'sx{k}', 0.0)
            self.declare_parameter(f'sy{k}', 0.0)
            self.declare_parameter(f'stheta{k}', 0.0)

        self.declare_parameter('kb_teleop', False)

        # check num_agents
        num_agents = self.get_parameter('num_agent').value
        if type(num_agents) != int or num_agents < 1 or num_agents > 10:
            raise ValueError('num_agents should be an int between 1 and 10.')
        self.num_agents = num_agents
        self.num_opps = num_agents - 1
        self.has_opp = self.num_opps > 0

        map_path = self.get_parameter('map_path').value
        map_ext = self.get_parameter('map_img_ext').value

        # env backend
        try:
            self.env = gym.make(
                'f110_gym:f110-v0',
                map=map_path,
                map_ext=map_ext,
                num_agents=num_agents,
                disable_env_checker=True,
            ).unwrapped
        except TypeError:
            self.env = gym.make(
                'f110_gym:f110-v0',
                map=map_path,
                map_ext=map_ext,
                num_agents=num_agents,
            ).unwrapped

        sx = float(self.get_parameter('sx').value)
        sy = float(self.get_parameter('sy').value)
        stheta = float(self.get_parameter('stheta').value)
        self.ego_pose = [sx, sy, stheta]
        self.ego_speed = [0.0, 0.0, 0.0]
        self.ego_requested_speed = 0.0
        self.ego_steer = 0.0
        self.ego_collision = False

        ego_scan_topic = self.get_parameter('ego_scan_topic').value
        ego_drive_topic = self.get_parameter('ego_drive_topic').value
        scan_fov = float(self.get_parameter('scan_fov').value)
        scan_beams = int(self.get_parameter('scan_beams').value)
        self.angle_min = -scan_fov / 2.0
        self.angle_max = scan_fov / 2.0
        self.angle_inc = scan_fov / scan_beams
        self.ego_namespace = self.get_parameter('ego_namespace').value
        ego_odom_topic = self.ego_namespace + '/' + self.get_parameter('ego_odom_topic').value
        self.scan_distance_to_base_link = float(self.get_parameter('scan_distance_to_base_link').value)

        opp_base_ns = self.get_parameter('opp_namespace').value
        opp_base_scan = self.get_parameter('opp_scan_topic').value
        opp_base_odom = self.get_parameter('opp_odom_topic').value
        opp_base_drive = self.get_parameter('opp_drive_topic').value
        ego_opp_odom_topic = self.ego_namespace + '/' + self.get_parameter('ego_opp_odom_topic').value

        self.opp_namespaces = []
        self.opp_poses = []
        self.opp_speeds = []
        self.opp_requested_speeds = []
        self.opp_steers = []
        self.opp_scans = []
        self.opp_drive_published = []

        init_poses = [[sx, sy, stheta]]
        for idx in range(1, num_agents):
            ns = opp_base_ns if num_agents == 2 else f'{opp_base_ns}_{idx}'
            ox = float(self.get_parameter(f'sx{idx}').value)
            oy = float(self.get_parameter(f'sy{idx}').value)
            oth = float(self.get_parameter(f'stheta{idx}').value)
            self.opp_namespaces.append(ns)
            self.opp_poses.append([ox, oy, oth])
            self.opp_speeds.append([0.0, 0.0, 0.0])
            self.opp_requested_speeds.append(0.0)
            self.opp_steers.append(0.0)
            self.opp_drive_published.append(False)
            init_poses.append([ox, oy, oth])

        init_arr = np.array(init_poses, dtype=np.float64)
        self.obs, _, self.done, _ = self.env.reset(init_arr)
        if num_agents == 1:
            self.env.step(np.array([[0.0, 0.0]]))
            self.obs, _, self.done, _ = self.env.reset(init_arr)

        self.ego_scan = list(self.obs['scans'][0])
        for i in range(self.num_opps):
            self.opp_scans.append(list(self.obs['scans'][i + 1]))

        # Load obstacle metadata if present next to map
        self.obstacles = []
        obs_json = os.path.join(os.path.dirname(map_path), 'Zandvoort_obstacles.json')
        if os.path.exists(obs_json):
            try:
                with open(obs_json, 'r') as f:
                    self.obstacles = json.load(f)
            except Exception:
                self.obstacles = []

        # sim physical step timer (100 Hz)
        self.drive_timer = self.create_timer(0.01, self.drive_timer_callback)
        # topic publishing timer (250 Hz)
        self.timer = self.create_timer(0.004, self.timer_callback)
        # obstacle marker publishing timer (1 Hz)
        self.obs_timer = self.create_timer(1.0, self._publish_obstacle_markers)

        # transform broadcaster
        self.br = TransformBroadcaster(self)

        # publishers
        self.ego_scan_pub = self.create_publisher(LaserScan, ego_scan_topic, 10)
        self.ego_odom_pub = self.create_publisher(Odometry, ego_odom_topic, 10)
        self.obstacle_pub = self.create_publisher(MarkerArray, '/obstacle_markers', 10)
        self.ego_drive_published = False

        self.opp_scan_pubs = []
        self.opp_odom_pubs = []
        self.opp_drive_subs = []
        self.ego_opp_odom_pub = None
        self.opp_ego_odom_pub = None

        for i in range(self.num_opps):
            idx = i + 1
            ns = self.opp_namespaces[i]
            scan_t = opp_base_scan if num_agents == 2 else f'{opp_base_scan}_{idx}'
            odom_t = f'{ns}/{opp_base_odom}'
            drive_t = opp_base_drive if num_agents == 2 else f'{opp_base_drive}_{idx}'
            self.opp_scan_pubs.append(self.create_publisher(LaserScan, scan_t, 10))
            self.opp_odom_pubs.append(self.create_publisher(Odometry, odom_t, 10))
            self.opp_drive_subs.append(
                self.create_subscription(
                    AckermannDriveStamped,
                    drive_t,
                    lambda msg, k=i: self._opp_drive_callback(msg, k),
                    10,
                )
            )

        if num_agents == 2:
            self.ego_opp_odom_pub = self.create_publisher(Odometry, ego_opp_odom_topic, 10)
            opp_ego_odom_topic = self.opp_namespaces[0] + '/' + self.get_parameter('opp_ego_odom_topic').value
            self.opp_ego_odom_pub = self.create_publisher(Odometry, opp_ego_odom_topic, 10)

        # ego subscribers
        self.ego_drive_sub = self.create_subscription(
            AckermannDriveStamped, ego_drive_topic, self.drive_callback, 10
        )
        self.ego_reset_sub = self.create_subscription(
            PoseWithCovarianceStamped, '/initialpose', self.ego_reset_callback, 10
        )
        if self.has_opp:
            self.opp_reset_sub = self.create_subscription(
                PoseStamped, '/goal_pose', self.opp_reset_callback, 10
            )

        if self.get_parameter('kb_teleop').value:
            self.teleop_sub = self.create_subscription(
                Twist, '/cmd_vel', self.teleop_callback, 10
            )

    def drive_callback(self, drive_msg):
        self.ego_requested_speed = float(drive_msg.drive.speed)
        self.ego_steer = float(drive_msg.drive.steering_angle)
        self.ego_drive_published = True

    def _opp_drive_callback(self, drive_msg, opp_idx):
        self.opp_requested_speeds[opp_idx] = float(drive_msg.drive.speed)
        self.opp_steers[opp_idx] = float(drive_msg.drive.steering_angle)
        self.opp_drive_published[opp_idx] = True

    def ego_reset_callback(self, pose_msg):
        rx = pose_msg.pose.pose.position.x
        ry = pose_msg.pose.pose.position.y
        q = pose_msg.pose.pose.orientation
        _, _, rtheta = euler.quat2euler([q.w, q.x, q.y, q.z], axes='sxyz')
        poses = [[rx, ry, rtheta]]
        for i in range(self.num_opps):
            poses.append([
                float(self.obs['poses_x'][i + 1]),
                float(self.obs['poses_y'][i + 1]),
                float(self.obs['poses_theta'][i + 1]),
            ])
        self.obs, _, self.done, _ = self.env.reset(np.array(poses, dtype=np.float64))

    def opp_reset_callback(self, pose_msg):
        if self.has_opp:
            rx = pose_msg.pose.position.x
            ry = pose_msg.pose.position.y
            q = pose_msg.pose.orientation
            _, _, rtheta = euler.quat2euler([q.w, q.x, q.y, q.z], axes='sxyz')
            poses = [list(self.ego_pose), [rx, ry, rtheta]]
            for i in range(1, self.num_opps):
                poses.append(list(self.opp_poses[i]))
            self.obs, _, self.done, _ = self.env.reset(np.array(poses, dtype=np.float64))

    def teleop_callback(self, twist_msg):
        if not self.ego_drive_published:
            self.ego_drive_published = True
        self.ego_requested_speed = twist_msg.linear.x
        if twist_msg.angular.z > 0.0:
            self.ego_steer = 0.3
        elif twist_msg.angular.z < 0.0:
            self.ego_steer = -0.3
        else:
            self.ego_steer = 0.0

    def drive_timer_callback(self):
        if not self.has_opp:
            if self.ego_drive_published:
                self.obs, _, self.done, _ = self.env.step(
                    np.array([[self.ego_steer, self.ego_requested_speed]])
                )
        else:
            if self.ego_drive_published and all(self.opp_drive_published):
                actions = [[self.ego_steer, self.ego_requested_speed]]
                for i in range(self.num_opps):
                    actions.append([self.opp_steers[i], self.opp_requested_speeds[i]])
                self.obs, _, self.done, _ = self.env.step(np.array(actions, dtype=np.float64))
        self._update_sim_state()

    def timer_callback(self):
        ts = self.get_clock().now().to_msg()

        # pub ego scan
        scan = LaserScan()
        scan.header.stamp = ts
        scan.header.frame_id = self.ego_namespace + '/laser'
        scan.angle_min = self.angle_min
        scan.angle_max = self.angle_max
        scan.angle_increment = self.angle_inc
        scan.range_min = 0.0
        scan.range_max = 30.0
        scan.ranges = self.ego_scan
        self.ego_scan_pub.publish(scan)

        # pub opponent scans
        for i in range(self.num_opps):
            opp_scan = LaserScan()
            opp_scan.header.stamp = ts
            opp_scan.header.frame_id = self.opp_namespaces[i] + '/laser'
            opp_scan.angle_min = self.angle_min
            opp_scan.angle_max = self.angle_max
            opp_scan.angle_increment = self.angle_inc
            opp_scan.range_min = 0.0
            opp_scan.range_max = 30.0
            opp_scan.ranges = self.opp_scans[i]
            self.opp_scan_pubs[i].publish(opp_scan)

        self._publish_odom(ts)
        self._publish_transforms(ts)
        self._publish_laser_transforms(ts)
        self._publish_wheel_transforms(ts)

    def _update_sim_state(self):
        self.ego_scan = list(self.obs['scans'][0])
        self.ego_pose[0] = float(self.obs['poses_x'][0])
        self.ego_pose[1] = float(self.obs['poses_y'][0])
        self.ego_pose[2] = float(self.obs['poses_theta'][0])
        self.ego_speed[0] = float(self.obs['linear_vels_x'][0])
        self.ego_speed[1] = float(self.obs['linear_vels_y'][0])
        self.ego_speed[2] = float(self.obs['ang_vels_z'][0])

        for i in range(self.num_opps):
            idx = i + 1
            self.opp_scans[i] = list(self.obs['scans'][idx])
            self.opp_poses[i][0] = float(self.obs['poses_x'][idx])
            self.opp_poses[i][1] = float(self.obs['poses_y'][idx])
            self.opp_poses[i][2] = float(self.obs['poses_theta'][idx])
            self.opp_speeds[i][0] = float(self.obs['linear_vels_x'][idx])
            self.opp_speeds[i][1] = float(self.obs['linear_vels_y'][idx])
            self.opp_speeds[i][2] = float(self.obs['ang_vels_z'][idx])

    def _make_odom(self, ts, ns, pose, speed):
        odom = Odometry()
        odom.header.stamp = ts
        odom.header.frame_id = 'map'
        odom.child_frame_id = ns + '/base_link'
        odom.pose.pose.position.x = pose[0]
        odom.pose.pose.position.y = pose[1]
        quat = euler.euler2quat(0.0, 0.0, pose[2], axes='sxyz')
        odom.pose.pose.orientation.x = quat[1]
        odom.pose.pose.orientation.y = quat[2]
        odom.pose.pose.orientation.z = quat[3]
        odom.pose.pose.orientation.w = quat[0]
        odom.twist.twist.linear.x = speed[0]
        odom.twist.twist.linear.y = speed[1]
        odom.twist.twist.angular.z = speed[2]
        return odom

    def _publish_odom(self, ts):
        ego_odom = self._make_odom(ts, self.ego_namespace, self.ego_pose, self.ego_speed)
        self.ego_odom_pub.publish(ego_odom)

        for i in range(self.num_opps):
            opp_odom = self._make_odom(ts, self.opp_namespaces[i], self.opp_poses[i], self.opp_speeds[i])
            self.opp_odom_pubs[i].publish(opp_odom)
            if self.num_agents == 2 and i == 0:
                self.opp_ego_odom_pub.publish(ego_odom)
                self.ego_opp_odom_pub.publish(opp_odom)

    def _send_base_tf(self, ts, ns, pose):
        t = Transform()
        t.translation.x = pose[0]
        t.translation.y = pose[1]
        t.translation.z = 0.0
        quat = euler.euler2quat(0.0, 0.0, pose[2], axes='sxyz')
        t.rotation.x = quat[1]
        t.rotation.y = quat[2]
        t.rotation.z = quat[3]
        t.rotation.w = quat[0]

        tf_msg = TransformStamped()
        tf_msg.transform = t
        tf_msg.header.stamp = ts
        tf_msg.header.frame_id = 'map'
        tf_msg.child_frame_id = ns + '/base_link'
        self.br.sendTransform(tf_msg)

    def _publish_transforms(self, ts):
        self._send_base_tf(ts, self.ego_namespace, self.ego_pose)
        for i in range(self.num_opps):
            self._send_base_tf(ts, self.opp_namespaces[i], self.opp_poses[i])

    def _send_wheel_tf(self, ts, ns, steer):
        wheel_ts = TransformStamped()
        wheel_quat = euler.euler2quat(0.0, 0.0, steer, axes='sxyz')
        wheel_ts.transform.rotation.x = wheel_quat[1]
        wheel_ts.transform.rotation.y = wheel_quat[2]
        wheel_ts.transform.rotation.z = wheel_quat[3]
        wheel_ts.transform.rotation.w = wheel_quat[0]
        wheel_ts.header.stamp = ts
        wheel_ts.header.frame_id = ns + '/front_left_hinge'
        wheel_ts.child_frame_id = ns + '/front_left_wheel'
        self.br.sendTransform(wheel_ts)
        wheel_ts.header.frame_id = ns + '/front_right_hinge'
        wheel_ts.child_frame_id = ns + '/front_right_wheel'
        self.br.sendTransform(wheel_ts)

    def _publish_wheel_transforms(self, ts):
        self._send_wheel_tf(ts, self.ego_namespace, self.ego_steer)
        for i in range(self.num_opps):
            self._send_wheel_tf(ts, self.opp_namespaces[i], self.opp_steers[i])

    def _send_laser_tf(self, ts, ns):
        scan_ts = TransformStamped()
        scan_ts.transform.translation.x = self.scan_distance_to_base_link
        scan_ts.transform.rotation.w = 1.0
        scan_ts.header.stamp = ts
        scan_ts.header.frame_id = ns + '/base_link'
        scan_ts.child_frame_id = ns + '/laser'
        self.br.sendTransform(scan_ts)

    def _publish_laser_transforms(self, ts):
        self._send_laser_tf(ts, self.ego_namespace)
        for i in range(self.num_opps):
            self._send_laser_tf(ts, self.opp_namespaces[i])

    def _publish_obstacle_markers(self):
        if not self.obstacles:
            return
        stamp = self.get_clock().now().to_msg()
        arr = MarkerArray()
        for obs in self.obstacles:
            oid = int(obs['id'])
            shape = obs['shape']
            cx, cy = float(obs['x']), float(obs['y'])
            r = float(obs['radius'])
            col = obs.get('color', [0.9, 0.2, 0.2])

            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = stamp
            m.ns = 'track_obstacles'
            m.id = oid
            m.action = Marker.ADD
            m.color.r = float(col[0])
            m.color.g = float(col[1])
            m.color.b = float(col[2])
            m.color.a = 0.92
            m.pose.orientation.w = 1.0

            if shape == 'circle':
                m.type = Marker.CYLINDER
                m.pose.position.x = cx
                m.pose.position.y = cy
                m.pose.position.z = 0.20
                m.scale.x = 2.0 * r
                m.scale.y = 2.0 * r
                m.scale.z = 0.40
            else:
                # Extruded 3D polygon prism via TRIANGLE_LIST
                m.type = Marker.TRIANGLE_LIST
                m.scale.x = 1.0
                m.scale.y = 1.0
                m.scale.z = 1.0
                verts = obs['vertices']
                n = len(verts)
                z_bot, z_top = 0.0, 0.40
                for k in range(n):
                    x1, y1 = verts[k]
                    x2, y2 = verts[(k + 1) % n]
                    # Top cap triangle
                    m.points.append(Point(x=cx, y=cy, z=z_top))
                    m.points.append(Point(x=x1, y=y1, z=z_top))
                    m.points.append(Point(x=x2, y=y2, z=z_top))
                    # Side quad (2 triangles)
                    m.points.append(Point(x=x1, y=y1, z=z_bot))
                    m.points.append(Point(x=x2, y=y2, z=z_bot))
                    m.points.append(Point(x=x2, y=y2, z=z_top))
                    m.points.append(Point(x=x1, y=y1, z=z_bot))
                    m.points.append(Point(x=x2, y=y2, z=z_top))
                    m.points.append(Point(x=x1, y=y1, z=z_top))
            arr.markers.append(m)
        self.obstacle_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    gym_bridge = GymBridge()
    rclpy.spin(gym_bridge)


if __name__ == '__main__':
    main()
