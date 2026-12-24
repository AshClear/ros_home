from setuptools import setup
import os
from glob import glob

package_name = 'robot_perception'

setup(
    name=package_name,
    version='1.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'weights'), glob('weights/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Home Robot Team',
    maintainer_email='team@home-robot.local',
    description='RGB-D YOLO fruit and person perception with 3D localization.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'perception_node = robot_perception.perception_node:main',
            'dataset_collector = robot_perception.dataset_collector:main',
        ],
    },
)
