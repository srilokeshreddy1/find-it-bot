"""Autonomous exploration: RTAB-Map + Nav2 + frontier explorer, one command.

Isaac Sim must be playing (sim/scenes/carter_warehouse_depth.usd).

Usage:
  ros2 launch findit_bringup exploration.launch.py
  ros2 launch findit_bringup exploration.launch.py explore:=false   # mapping + Nav2 only
  ros2 launch findit_bringup exploration.launch.py custom_bt:=false # Nav2's default behaviour tree
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _include(name, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("findit_bringup"), "launch", name])),
        launch_arguments=args.items(),
    )


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")

    explorer = Node(
        package="findit_ros",
        executable="frontier_explorer",
        name="frontier_explorer",
        output="screen",
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(LaunchConfiguration("explore")),
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("explore", default_value="true"),
        DeclareLaunchArgument("custom_bt", default_value="true",
                              description="Find-It behaviour tree (keep path while valid, back up first)"),
        _include("mapping.launch.py", use_sim_time=use_sim_time),
        # give RTAB-Map a few seconds to publish the first map and map->odom TF
        TimerAction(period=5.0, actions=[_include("nav2.launch.py", use_sim_time=use_sim_time,
                                                  custom_bt=LaunchConfiguration("custom_bt"))]),
        TimerAction(period=10.0, actions=[explorer]),
    ])
