cmake_minimum_required(VERSION 3.8)
project(robot_navigation)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch maps
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/auto_explore_slam.py
    scripts/scan_costmap_relay.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
