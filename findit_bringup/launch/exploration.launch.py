"""Autonomous exploration: RTAB-Map + Nav2 + frontier explorer (+ perception), one command.

Isaac Sim must be playing (sim/scenes/office_carter.usd).

Usage:
  ros2 launch findit_bringup exploration.launch.py
  ros2 launch findit_bringup exploration.launch.py explore:=false   # mapping + Nav2 only
  ros2 launch findit_bringup exploration.launch.py custom_bt:=false # Nav2's default behaviour tree
  # everything at once: mapping, Nav2, RViz, perception (both cameras) and the explorer
  ros2 launch findit_bringup exploration.launch.py perception:=true cameras:=front,mast \\
      save_dir:=$HOME/find-it-bot/data/keyframes_office5

Perception runs with the perception venv's Python (torch, transformers), like
`python -m findit_ros.perception_node` by hand. With perception on, the explorer waits 30 s
(models loading) so the first rooms are seen too. Ctrl+C stops everything; perception saves
its object map on the way out.
"""

import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction,
                            TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _include(name, **args):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("findit_bringup"), "launch", name])),
        launch_arguments=args.items(),
    )


def _true(context, name):
    return LaunchConfiguration(name).perform(context).lower() in ("true", "1", "yes")


def _late_nodes(context):
    """Perception (optional) and the explorer, started after mapping and Nav2."""
    actions = []
    perception = _true(context, "perception")
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    if perception:
        cmd = [os.path.expanduser(LaunchConfiguration("perception_python").perform(context)),
               "-m", "findit_ros.perception_node", "--ros-args",
               "-p", f"use_sim_time:={use_sim_time}", "-p", "global_frame:=map",
               "-p", f"cameras:={LaunchConfiguration('cameras').perform(context)}"]
        save_dir = LaunchConfiguration("save_dir").perform(context)
        if save_dir:
            cmd += ["-p", f"save_dir:={os.path.expanduser(save_dir)}"]
        actions.append(TimerAction(period=8.0, actions=[
            ExecuteProcess(cmd=cmd, name="perception", output="screen", sigterm_timeout="30")]))
    if _true(context, "explore"):
        explorer = Node(package="findit_ros", executable="frontier_explorer", name="frontier_explorer",
                        output="screen", parameters=[{"use_sim_time": use_sim_time == "true"}])
        actions.append(TimerAction(period=30.0 if perception else 10.0, actions=[explorer]))
    return actions


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("explore", default_value="true"),
        DeclareLaunchArgument("controller", default_value="nav2",
                              description="local controller: nav2 | teacher | student (Day 7 learned policy)"),
        DeclareLaunchArgument("localization", default_value="false",
                              description="true: reuse the saved RTAB-Map database instead of mapping from scratch"),
        DeclareLaunchArgument("custom_bt", default_value="true",
                              description="Find-It behaviour tree (keep path while valid, back up first)"),
        DeclareLaunchArgument("perception", default_value="false",
                              description="also start the perception + 3D mapping node"),
        DeclareLaunchArgument("cameras", default_value="front,mast"),
        DeclareLaunchArgument("save_dir", default_value="", description="save keyframes here (optional)"),
        DeclareLaunchArgument("perception_python", default_value="~/find-it-bot/.venv-perception/bin/python"),
        _include("mapping.launch.py", use_sim_time=use_sim_time, localization=LaunchConfiguration("localization")),
        # give RTAB-Map a few seconds to publish the first map and map->odom TF
        TimerAction(period=5.0, actions=[_include("nav2.launch.py", use_sim_time=use_sim_time,
                                                  custom_bt=LaunchConfiguration("custom_bt"),
                                                  controller=LaunchConfiguration("controller"))]),
        OpaqueFunction(function=_late_nodes),
    ])
