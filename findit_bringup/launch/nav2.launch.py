"""Nav2 for Nova Carter on top of RTAB-Map (run mapping.launch.py first).

Launches only controller, planner, behaviors and BT navigator, with a lifecycle
manager. The controller publishes straight to /cmd_vel, which Isaac Sim reads.

Usage:
  ros2 launch findit_bringup nav2.launch.py
Then use "2D Goal Pose" in RViz.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

NAV2_NODES = [
    ("nav2_controller", "controller_server"),
    ("nav2_planner", "planner_server"),
    ("nav2_behaviors", "behavior_server"),
    ("nav2_bt_navigator", "bt_navigator"),
]


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    params = LaunchConfiguration("params_file")

    nodes = [
        Node(
            package=pkg,
            executable=exe,
            name=exe,
            output="screen",
            parameters=[params, {"use_sim_time": use_sim_time}],
        )
        for pkg, exe in NAV2_NODES
    ]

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
        DeclareLaunchArgument(
            "params_file",
            default_value=PathJoinSubstitution([FindPackageShare("findit_bringup"), "config", "nav2_params.yaml"]),
        ),
        *nodes,
        lifecycle,
    ])
