from setuptools import setup

package_name = 'robot_manipulation'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Home Robot Team',
    maintainer_email='team@home-robot.local',
    description='4-DOF robotic arm grasping and 0.5m human-following placement.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'manipulation_node = robot_manipulation.manipulation_node:main',
            'human_follower_node = robot_manipulation.human_follower_node:main',
        ],
    },
)
