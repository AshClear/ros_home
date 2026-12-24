import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_world = get_package_share_directory('home_world')
    pkg_desc = get_package_share_directory('robot_description')

    gui = LaunchConfiguration('gui')
    move_humans = LaunchConfiguration('move_humans')

    world_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_world, 'launch', 'home_world.launch.py')
        ),
        launch_arguments={'gui': gui, 'move_humans': move_humans}.items(),
    )

    # Delay robot spawn slightly so Gazebo physics and world plugins finish initializing cleanly
    spawn_robot = TimerAction(
        period=3.5,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_desc, 'launch', 'spawn_robot.launch.py')
                )
            )
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('move_humans', default_value='true'),
        world_launch,
        spawn_robot,
    ])
