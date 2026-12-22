import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_dir = get_package_share_directory('rover_bringup')
    params = os.path.join(bringup_dir, 'params', 'rover_params.yaml')
    map_name = LaunchConfiguration('map_name')

    return LaunchDescription([
        DeclareLaunchArgument('map_name', default_value='office_corridor'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(bringup_dir, 'launch', 'rover_base.launch.py'))),
        Node(
            package='rover_mapping',
            executable='mapping_recorder_node',
            name='mapping_recorder_node',
            parameters=[params, {'map_name': map_name, 'auto_start': True}],
            output='screen',
        ),
    ])
