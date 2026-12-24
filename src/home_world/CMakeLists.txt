cmake_minimum_required(VERSION 3.8)
project(home_world)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY worlds models launch config
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/human_trajectory_controller.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
