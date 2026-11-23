"""Nav2 for Nova Carter on top of RTAB-Map (run mapping.launch.py first).

Launches only controller, planner, behaviors and BT navigator, with a lifecycle
manager. The controller publishes straight to /cmd_vel, which Isaac Sim reads.

Usage:
  ros2 launch findit_bringup nav2.launch.py              # our behaviour tree (config/navigate_replan_if_invalid.xml)
  ros2 launch findit_bringup nav2.launch.py controller:=teacher   # Day 7: the learned policy drives (or student)
  ros2 launch findit_bringup nav2.launch.py custom_bt:=false   # Nav2's default tree
Then use "2D Goal Pose" in RViz.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

NAV2_NODES = [
    ("nav2_controller", "controller_server"),
    ("nav2_planner", "planner_server"),
    ("nav2_behaviors", "behavior_server"),
    ("nav2_bt_navigator", "bt_navigator"),
]


def _nav2_nodes(context):
    use_sim_time = LaunchConfiguration("use_sim_time")
    params = LaunchConfiguration("params_file")
    custom_bt = LaunchConfiguration("custom_bt").perform(context).lower() in ("true", "1", "yes")
    bt_xml = os.path.join(get_package_share_directory("findit_bringup"), "config", "navigate_replan_if_invalid.xml")
    controller = LaunchConfiguration("controller").perform(context).lower()
    if controller not in ("nav2", "teacher", "student"):
        raise RuntimeError(f"controller:={controller}: use nav2, teacher or student")
    nodes = []
    for pkg, exe in NAV2_NODES:
        extra = {"use_sim_time": use_sim_time}
        if exe == "bt_navigator" and custom_bt:
            extra["default_nav_to_pose_bt_xml"] = bt_xml
        remap = []
        if exe == "controller_server" and controller != "nav2":
            remap = [("cmd_vel", "/cmd_vel_nav2")]         # Nav2's controller still runs; its output is the gate
            # RPP's own collision check simulates RPP's commands, not the policy's: off, or it aborts goals
            # whenever the policy takes a different line around an obstacle
            extra["FollowPath.use_collision_detection"] = False
        nodes.append(Node(package=pkg, executable=exe, name=exe, output="screen", parameters=[params, extra],
                          remappings=remap))
    if controller != "nav2":
        # the learned policy (Day 7) drives Nav2's path; needs torch -> the perception venv
        py = os.path.expanduser(LaunchConfiguration("policy_python").perform(context))
        nodes.append(ExecuteProcess(
            cmd=[py, "-m", "findit_ros.learned_controller", "--ros-args",
                 "-p", f"use_sim_time:={LaunchConfiguration('use_sim_time').perform(context)}",
                 "-p", f"mode:={controller}"],
            name="learned_controller", output="screen"))
    return nodes


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")

    lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_navigation",
        output="screen",
        parameters=[{
            "use_sim_time": use_sim_time,
            "autostart": True,
            "node_names": [exe for _, exe in NAV2_NODES],
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("controller", default_value="nav2",
                              description="nav2 (Regulated Pure Pursuit) | teacher (learned, LiDAR) | student (learned, depth)"),
        DeclareLaunchArgument("policy_python", default_value="~/find-it-bot/.venv-perception/bin/python"),
        DeclareLaunchArgument("custom_bt", default_value="true",
                              description="our behaviour tree: keep the path while valid, back up first"),
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([FindPackageShare("findit_bringup"), "config", "nav2_params.yaml"]),
        ),
        OpaqueFunction(function=_nav2_nodes),
        lifecycle,
    ])
