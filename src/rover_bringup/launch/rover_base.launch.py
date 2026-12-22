import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(get_package_share_directory('rover_bringup'), 'params', 'rover_params.yaml')
    return LaunchDescription([
        Node(package='rover_vision', executable='aruco_detector_node', name='aruco_detector_node', parameters=[params], output='screen'),
        Node(package='rover_localization', executable='ekf_localization_node', name='ekf_localization_node', parameters=[params], output='screen'),
        Node(package='rover_gateway_bridge', executable='ws_gateway_bridge_node', name='ws_gateway_bridge_node', parameters=[params], output='screen'),
    ])
