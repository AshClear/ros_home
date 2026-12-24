import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_bringup = get_package_share_directory('robot_bringup')
    pkg_nav = get_package_share_directory('robot_navigation')

    fastdds_udp_xml = os.path.join(pkg_bringup, 'config', 'fastdds_udp_only.xml')
    default_map = os.path.join(pkg_nav, 'maps', 'home_apartment_map.yaml')

    gui = LaunchConfiguration('gui')
    rviz = LaunchConfiguration('rviz')
    move_humans = LaunchConfiguration('move_humans')
    map_yaml = LaunchConfiguration('map')
    deepseek_api_key = LaunchConfiguration('deepseek_api_key')
    deepseek_model = LaunchConfiguration('deepseek_model')
    deepseek_thinking_level = LaunchConfiguration('deepseek_thinking_level')

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_bringup, 'launch', 'sim_only.launch.py')
        ),
        launch_arguments={'gui': gui, 'move_humans': move_humans}.items(),
    )

    nav_launch = TimerAction(
        period=11.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_nav, 'launch', 'navigation.launch.py')
                ),
                launch_arguments={'map': map_yaml, 'use_sim_time': 'true', 'rviz': rviz}.items(),
            )
        ],
    )

    perception_node = TimerAction(
        period=12.0,
        actions=[
            Node(
                package='robot_perception',
                executable='perception_node',
                name='perception_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            )
        ],
    )

    manipulation_node = TimerAction(
        period=12.0,
        actions=[
            Node(
                package='robot_manipulation',
                executable='manipulation_node',
                name='manipulation_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            ),
            Node(
                package='robot_manipulation',
                executable='human_follower_node',
                name='human_follower_node',
                output='screen',
                parameters=[{'use_sim_time': True}],
            ),
        ],
    )

    orchestrator_node = TimerAction(
        period=15.0,
        actions=[
            Node(
                package='robot_llm_planner',
                executable='task_orchestrator',
                name='task_orchestrator',
                output='screen',
                parameters=[
                    {'use_sim_time': True},
                    {'deepseek_api_key': deepseek_api_key},
                    {'deepseek_model': deepseek_model},
                    {'deepseek_thinking_level': deepseek_thinking_level},
                ],
            )
        ],
    )

    return LaunchDescription([
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', fastdds_udp_xml),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('move_humans', default_value='true'),
        DeclareLaunchArgument('map', default_value=default_map),
        DeclareLaunchArgument('deepseek_api_key', default_value=''),
        DeclareLaunchArgument('deepseek_model', default_value='deepseek-flash'),
        DeclareLaunchArgument('deepseek_thinking_level', default_value='low'),
        sim_launch,
        nav_launch,
        perception_node,
        manipulation_node,
        orchestrator_node,
    ])
