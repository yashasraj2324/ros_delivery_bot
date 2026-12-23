import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('rover_bringup'), 'params', 'rover_params.yaml')
    map_name = LaunchConfiguration('map_name')
    backend_ws_url = LaunchConfiguration('backend_ws_url')

    return LaunchDescription([
        DeclareLaunchArgument('map_name', default_value='office_corridor'),
        DeclareLaunchArgument('backend_ws_url', default_value='ws://127.0.0.1:8021/ws/robot'),
        Node(
            package='micro_ros_agent',
            executable='micro_ros_agent',
            name='micro_ros_agent',
            arguments=['udp4', '--port', '8888'],
            output='screen',
        ),
        Node(package='rover_vision', executable='aruco_detector_node', name='aruco_detector_node', parameters=[params], output='screen'),
        Node(package='rover_localization', executable='ekf_localization_node', name='ekf_localization_node', parameters=[params], output='screen'),
        Node(package='rover_mapping', executable='mapping_recorder_node', name='mapping_recorder_node', parameters=[params, {'map_name': map_name, 'auto_start': False}], output='screen'),
        Node(package='rover_navigation', executable='planner_nav_node', name='planner_nav_node', parameters=[params, {'map_name': map_name}], output='screen'),
        Node(package='rover_gateway_bridge', executable='ws_gateway_bridge_node', name='ws_gateway_bridge_node', parameters=[params, {'backend_ws_url': backend_ws_url}], output='screen'),
    ])
