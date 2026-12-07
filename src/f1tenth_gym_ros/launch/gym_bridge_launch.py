# MIT License
# Copyright (c) 2020 Hongrui Zheng

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command
from ament_index_python.packages import get_package_share_directory
import os
import yaml


def generate_launch_description():
    ld = LaunchDescription()
    pkg_share = get_package_share_directory('f1tenth_gym_ros')
    config = os.path.join(pkg_share, 'config', 'sim.yaml')
    config_dict = yaml.safe_load(open(config, 'r'))
    params = config_dict['bridge']['ros__parameters']
    # Optional overrides (used by ./runsimall): SIM_NUM_AGENT, SIM_MAP
    if os.environ.get('SIM_NUM_AGENT'):
        params['num_agent'] = int(os.environ['SIM_NUM_AGENT'])
    if os.environ.get('SIM_MAP'):
        params['map_path'] = os.path.join(pkg_share, 'maps', os.environ['SIM_MAP'])
    num_agent = int(params['num_agent'])
    opp_base_ns = params.get('opp_namespace', 'opp_racecar')

    map_path = params['map_path']
    if not os.path.exists(map_path + '.yaml'):
        map_path = os.path.join(pkg_share, 'maps', 'Zandvoort_map')
        params['map_path'] = map_path

    bridge_node = Node(
        package='f1tenth_gym_ros',
        executable='gym_bridge',
        name='bridge',
        parameters=[params],
    )
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz',
        arguments=['-s', '', '-d', os.path.join(pkg_share, 'launch', 'gym_bridge.rviz')],
    )
    map_server_node = Node(
        package='nav2_map_server',
        executable='map_server',
        parameters=[
            {'yaml_filename': params['map_path'] + '.yaml'},
            {'topic': 'map'},
            {'frame_id': 'map'},
            {'output': 'screen'},
            {'use_sim_time': True},
        ],
    )
    nav_lifecycle_node = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[
            {'use_sim_time': True},
            {'autostart': True},
            {'node_names': ['map_server']},
        ],
    )
    ego_robot_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='ego_robot_state_publisher',
        parameters=[
            {
                'robot_description': Command(
                    ['xacro ', os.path.join(pkg_share, 'launch', 'ego_racecar.xacro')]
                )
            }
        ],
        remappings=[('/robot_description', 'ego_robot_description')],
    )

    ld.add_action(rviz_node)
    ld.add_action(bridge_node)
    ld.add_action(nav_lifecycle_node)
    ld.add_action(map_server_node)
    ld.add_action(ego_robot_publisher)

    # Distinct colors for up to 4+ opponent cars
    opp_colors = [
        ('1.0', '0.55', '0.10'),  # Opp 1: Orange
        ('0.15', '0.85', '0.30'), # Opp 2: Green
        ('0.75', '0.25', '0.95'), # Opp 3: Purple
        ('0.95', '0.20', '0.20'), # Opp 4: Red
        ('0.95', '0.85', '0.10'), # Opp 5: Yellow
    ]
    opp_xacro = os.path.join(pkg_share, 'launch', 'opp_racecar.xacro')

    for i in range(1, num_agent):
        car_ns = opp_base_ns if num_agent == 2 else f'{opp_base_ns}_{i}'
        desc_topic = 'opp_robot_description' if num_agent == 2 else f'opp_robot_description_{i}'
        r, g, b = opp_colors[(i - 1) % len(opp_colors)]
        opp_pub = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name=f'opp_robot_state_publisher_{i}',
            parameters=[
                {
                    'robot_description': Command([
                        'xacro ', opp_xacro,
                        f' car_name:={car_ns}',
                        f' color_r:={r}',
                        f' color_g:={g}',
                        f' color_b:={b}',
                    ])
                }
            ],
            remappings=[('/robot_description', desc_topic)],
        )
        ld.add_action(opp_pub)

    return ld
