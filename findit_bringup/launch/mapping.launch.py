"""RTAB-Map 3D SLAM for Nova Carter in Isaac Sim.

Inputs (from sim/scenes/carter_warehouse_depth.usd):
  RGB    /front_stereo_camera/left/image_raw      frame front_stereo_camera_left_optical
  Depth  /front_stereo_camera/left/depth          frame front_stereo_camera_left_optical
  Info   /front_stereo_camera/left/camera_info
  LiDAR  /front_3d_lidar/lidar_points             frame front_3d_lidar
  Odom   /chassis/odom                            odom -> base_link

Outputs: map -> odom TF, 2D occupancy grid and 3D cloud map.

Usage:
  ros2 launch findit_bringup mapping.launch.py
  ros2 launch findit_bringup mapping.launch.py localization:=true   # reuse saved map
"""

import math
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

# RTAB-Map parameters. LiDAR ICP for registration (robust in a feature-poor
# warehouse), 2D grid from the 3D LiDAR, robot constrained to the floor plane.
RTABMAP_ARGS = " ".join(
    [
        "--Reg/Strategy 1",               # 1 = ICP (LiDAR), 0 = visual, 2 = both
        "--Reg/Force3DoF true",           # ground robot: x, y, yaw only
        "--RGBD/NeighborLinkRefining true",
        "--RGBD/ProximityBySpace true",
        "--Icp/VoxelSize 0.1",
        "--Icp/PointToPlane true",
        "--Icp/MaxCorrespondenceDistance 0.5",
        "--Grid/Sensor 0",                # build the 2D grid from the LiDAR cloud
        "--Grid/RayTracing true",         # mark cells between sensor and hits as free (fills ring gaps)
        "--Grid/RangeMax 10.0",
        "--Mem/LaserScanVoxelSize 0.1",   # downsample the LiDAR cloud (ray tracing cost)
        "--Grid/MaxGroundHeight 0.05",
        "--Grid/MaxObstacleHeight 1.5",
        "--Grid/CellSize 0.05",
        "--Mem/NotLinkedNodesKept false",
        "--RGBD/ProximityPathMaxNeighbors 1",  # recommended with ICP + scan cloud
        "--Mem/DepthAsMask false",        # RGB 1920x1200 vs depth 1280x720: mask not usable
        "--Mem/DepthCompressionFormat .png",  # keep 32-bit float depth in the database
    ]
)


MAST_TILT_DEG = 20.0   # must match tools/add_mast_camera.py


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    localization = LaunchConfiguration("localization")
    rviz = LaunchConfiguration("rviz")

    # Isaac Sim stamps camera images with front_stereo_camera_left_optical, but
    # only publishes front_stereo_camera_left_rgb in TF. Both are the same
    # optical frame (z forward), so link them with an identity transform.
    optical_frame_fix = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="front_left_optical_alias",
        arguments=[
            "--frame-id", "front_stereo_camera_left_rgb",
            "--child-frame-id", "front_stereo_camera_left_optical",
        ],
        parameters=[{"use_sim_time": use_sim_time}],
    )

    # Mast camera (tools/add_mast_camera.py): Isaac publishes base_link -> mast_camera (robot-aligned,
    # 1.3 m up); images are stamped mast_camera_optical = tilted 20 deg down, then the usual optical axes
    # (z forward, x right, y down). Harmless when the scene has no mast camera.
    def _quat_mul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)
    half = math.radians(MAST_TILT_DEG) / 2
    qx, qy, qz, qw = _quat_mul((0.0, math.sin(half), 0.0, math.cos(half)), (-0.5, 0.5, -0.5, 0.5))
    mast_optical = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="mast_camera_optical_tf",
        arguments=[
            "--frame-id", "mast_camera", "--child-frame-id", "mast_camera_optical",
            "--qx", f"{qx:.6f}", "--qy", f"{qy:.6f}", "--qz", f"{qz:.6f}", "--qw", f"{qw:.6f}",
        ],
        parameters=[{"use_sim_time": use_sim_time}],
    )

    # Depth image -> point cloud for Nav2. The roof-mounted 3D LiDAR cannot see
    # low obstacles closer than ~1.5 m (e.g. forklift forks); the front depth
    # camera (0.35 m high, looking ahead) can.
    depth_cloud = Node(
        package="rtabmap_util",
        executable="point_cloud_xyz",
        name="front_depth_cloud",
        parameters=[{
            "use_sim_time": use_sim_time,
            "decimation": 8,          # 1920x1200 -> 240x150 points
            "voxel_size": 0.05,
            "max_depth": 2.5,
            "approx_sync": False,     # depth and camera_info come from the same camera
        }],
        remappings=[
            ("depth/image", "/front_stereo_camera/left/depth"),
            ("depth/camera_info", "/front_stereo_camera/left/camera_info"),
            ("cloud", "/front_depth/points"),
        ],
    )

    # Scoped group: arguments passed to rtabmap.launch.py (e.g. rviz:=false)
    # must not leak back and overwrite our own launch arguments.
    rtabmap = GroupAction(scoped=True, actions=[IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("rtabmap_launch"), "launch", "rtabmap.launch.py"])
        ),
        launch_arguments={
            "use_sim_time": use_sim_time,
            "localization": localization,
            "rtabmap_args": PythonExpression(
                ["'", RTABMAP_ARGS, "' + ('' if '", localization, "' == 'true' else ' --delete_db_on_start')"]
            ),
            "database_path": os.path.expanduser("~/.ros/findit_rtabmap.db"),
            # Robot and odometry: use the simulator's wheel odometry
            "frame_id": "base_link",
            "odom_topic": "/chassis/odom",
            "visual_odometry": "false",
            "icp_odometry": "false",
            # RGB-D camera
            "rgb_topic": "/front_stereo_camera/left/image_raw",
            "depth_topic": "/front_stereo_camera/left/depth",
            "camera_info_topic": "/front_stereo_camera/left/camera_info",
            "approx_sync": "true",
            "approx_sync_max_interval": "0.1",
            # 3D LiDAR
            "subscribe_scan_cloud": "true",
            "scan_cloud_topic": "/front_3d_lidar/lidar_points",
            # We use our own RViz config instead of rtabmap_viz
            "rtabmap_viz": "false",
            "rviz": "false",
        }.items(),
    )])

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", PathJoinSubstitution([FindPackageShare("findit_bringup"), "rviz", "mapping.rviz"])],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(rviz),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("localization", default_value="false",
                                  description="true = localize in the saved map instead of building a new one"),
            DeclareLaunchArgument("rviz", default_value="true"),
            optical_frame_fix,
        mast_optical,
            depth_cloud,
            rtabmap,
            rviz_node,
        ]
    )
