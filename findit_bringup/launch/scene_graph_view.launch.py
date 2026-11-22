"""Look at a saved scene graph in RViz (no Isaac, no mapping):

    ros2 launch findit_bringup scene_graph_view.launch.py \
        scene_graph:=data/scene_graph/scene_graph.json grid:=data/maps/office_run6.npz

Starts the scene graph node in viewer mode (inside .venv-perception) and RViz with scene_graph.rviz.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _viewer(context):
    path = lambda name: os.path.abspath(os.path.expanduser(LaunchConfiguration(name).perform(context)))
    cmd = [os.path.expanduser(LaunchConfiguration("perception_python").perform(context)),
           "-m", "findit_ros.scene_graph_node", "--ros-args",
           "-p", f"load:={path('scene_graph')}", "-p", f"grid_file:={path('grid')}",
           "-p", f"show_near:={LaunchConfiguration('show_near').perform(context)}"]
    return [ExecuteProcess(cmd=cmd, name="scene_graph", output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scene_graph", default_value="~/find-it-bot/data/scene_graph/scene_graph.json"),
        DeclareLaunchArgument("grid", default_value="~/find-it-bot/data/maps/office_run6.npz"),
        DeclareLaunchArgument("show_near", default_value="false"),
        DeclareLaunchArgument("perception_python", default_value="~/find-it-bot/.venv-perception/bin/python"),
        OpaqueFunction(function=_viewer),
        Node(package="rviz2", executable="rviz2", name="rviz2", output="log",
             arguments=["-d", PathJoinSubstitution([FindPackageShare("findit_bringup"), "rviz", "scene_graph.rviz"])]),
    ])
