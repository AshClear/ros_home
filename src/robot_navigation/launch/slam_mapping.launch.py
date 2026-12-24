import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_nav = get_package_share_directory('robot_navigation')
    pkg_slam = get_package_share_directory('slam_toolbox')
    pkg_desc = get_package_share_directory('robot_description')

    use_sim_time = LaunchConfiguration('use_sim_time')
    slam_params = os.path.join(pkg_nav, 'config', 'mapper_params_online_async.yaml')
    rviz_cfg = os.path.join(pkg_desc, 'rviz', 'home_robot.rviz')

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_slam, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'slam_params_file': slam_params,
        }.items(),
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        slam_launch,
        rviz_node,
    ])
