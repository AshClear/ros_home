from setuptools import setup

package_name = 'robot_llm_planner'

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
    description='DeepSeek LLM planner, semantic memory, voice/text CLI, and end-to-end orchestrator.',
    license='MIT',
    entry_points={
        'console_scripts': [
            'task_orchestrator = robot_llm_planner.task_orchestrator:main',
            'user_interface = robot_llm_planner.user_interface:main',
        ],
    },
)
