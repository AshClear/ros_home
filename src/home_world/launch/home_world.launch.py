import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_home_world = get_package_share_directory('home_world')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    world_file = os.path.join(pkg_home_world, 'worlds', 'home_apartment.world')
    models_path = os.path.join(pkg_home_world, 'models')

    existing_model_path = os.environ.get('GAZEBO_MODEL_PATH', '')
    combined_model_path = (
        f'{models_path}:{existing_model_path}' if existing_model_path else models_path
    )

    gui_arg = DeclareLaunchArgument(
        'gui', default_value='true', description='Start Gazebo GUI client'
    )
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true', description='Use Gazebo simulation clock'
    )
    move_humans_arg = DeclareLaunchArgument(
        'move_humans', default_value='true', description='Enable preset dynamic human trajectories'
    )

    set_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH', value=combined_model_path
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={
            'world': world_file,
            'gui': LaunchConfiguration('gui'),
            'verbose': 'false',
        }.items(),
    )

    human_controller = Node(
        package='home_world',
        executable='human_trajectory_controller.py',
        name='human_trajectory_controller',
        output='screen',
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')},
            {'enabled': LaunchConfiguration('move_humans')},
            {'config_file': os.path.join(pkg_home_world, 'config', 'human_trajectories.yaml')},
        ],
    )

    return LaunchDescription([
        gui_arg,
        use_sim_time_arg,
        move_humans_arg,
        set_model_path,
        gazebo,
        human_controller,
    ])
