"""Add a mast camera to Nova Carter: RGB + depth + camera_info on ROS 2, plus its TF frame.

Run inside Isaac Sim with office_carter.usd open and STOPPED (robot at its start pose):
    Window -> Script Editor, paste and press Ctrl+Enter:
    exec(open('/home/sri-lokesh-reddy/find-it-bot/tools/add_mast_camera.py').read())
Then File -> Save (Ctrl+S) to keep it in office_carter.usd. Running it twice replaces the camera.

What it creates (node types copied from the robot's own front-camera graphs, see data/camera_inspect.txt):
  .../chassis_link/sensors/mast_camera            Xform, 1.30 m above chassis_link, robot-aligned
  .../chassis_link/sensors/mast_camera/camera     pinhole camera, same lens as the front Hawk,
                                                  looking forward and tilted TILT_DEG down
  .../chassis_link/sensors/mast_camera/ROS_Camera_Mast   OmniGraph:
        tick -> run one frame -> render product (960x600) -> /mast_camera/image_raw  (rgb)
                                                          -> /mast_camera/depth      (depth, metres)
                                                          -> /mast_camera/camera_info
        all stamped with frame_id "mast_camera_optical"
  TF: published by OUR launch file, not by Isaac (editing Isaac's TF graph at runtime didn't take
      effect): mapping.launch.py publishes front_stereo_camera -> mast_camera (fixed offset, both
      robot-aligned) and mast_camera -> mast_camera_optical (tilt + optical axes).
      Keep X / Z / TILT_DEG here in sync with MAST_* in findit_bringup/launch/mapping.launch.py.
The camera has no body or collider (a "virtual mast"): the LiDAR and physics don't see it.
"""

import math

import omni.graph.core as og
import omni.usd
from pxr import Gf, Sdf, UsdGeom

ROBOT = "/World/Nova_Carter_ROS"
SENSORS = ROBOT + "/chassis_link/sensors"
MAST = SENSORS + "/mast_camera"
CAM = MAST + "/camera"
GRAPH = MAST + "/ROS_Camera_Mast"
TF_NODE = ROBOT + "/transform_tree_odometry/ComputeTF_tf_tree_base_link_to_sensors"

X, Z = 0.10, 1.30          # metres relative to chassis_link (front Hawk: x 0.10, z 0.35)
TILT_DEG = 20.0            # look down
WIDTH, HEIGHT = 960, 600   # same aspect as the front camera (5.76 x 3.6 mm sensor)
FRAME_ID = "mast_camera_optical"
NAMESPACE = "mast_camera"

stage = omni.usd.get_context().get_stage()
if stage.GetPrimAtPath(MAST):
    stage.RemovePrim(MAST)
    print("removed the previous mast camera")

# --- mast frame (robot-aligned) and the camera -------------------------------------------------
mast = UsdGeom.Xform.Define(stage, MAST)
mast.AddTranslateOp().Set(Gf.Vec3d(X, 0.0, Z))

cam = UsdGeom.Camera.Define(stage, CAM)
front = UsdGeom.Camera(stage.GetPrimAtPath(SENSORS + "/front_hawk/left/camera_left"))
cam.CreateFocalLengthAttr(front.GetFocalLengthAttr().Get() if front else 2.8734)
cam.CreateHorizontalApertureAttr(5.76)
cam.CreateVerticalApertureAttr(3.6)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.076, 100.0))
cam.CreateProjectionAttr("perspective")
cam.GetPrim().CreateAttribute("cameraProjectionType", Sdf.ValueTypeNames.Token).Set("pinhole")
# front Hawk camera orientation relative to chassis_link (looks forward), then pitch down about +Y
q_front = Gf.Quatd(-0.5, Gf.Vec3d(-0.5, 0.5, 0.5))
h = math.radians(TILT_DEG) / 2
q_pitch = Gf.Quatd(math.cos(h), Gf.Vec3d(0.0, math.sin(h), 0.0))
cam.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(q_pitch * q_front)

# --- ROS 2 graph: render product -> rgb, depth, camera_info ------------------------------------
keys = og.Controller.Keys
og.Controller.edit(
    {"graph_path": GRAPH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("run_one_frame", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
            ("render_product", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("context", "isaacsim.ros2.bridge.ROS2Context"),
            ("publish_rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("publish_depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("publish_info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ],
        keys.SET_VALUES: [
            ("render_product.inputs:width", WIDTH),
            ("render_product.inputs:height", HEIGHT),
            ("publish_rgb.inputs:type", "rgb"),
            ("publish_rgb.inputs:topicName", "image_raw"),
            ("publish_rgb.inputs:frameId", FRAME_ID),
            ("publish_rgb.inputs:nodeNamespace", NAMESPACE),
            ("publish_rgb.inputs:resetSimulationTimeOnStop", True),
            ("publish_depth.inputs:type", "depth"),
            ("publish_depth.inputs:topicName", "depth"),
            ("publish_depth.inputs:frameId", FRAME_ID),
            ("publish_depth.inputs:nodeNamespace", NAMESPACE),
            ("publish_depth.inputs:resetSimulationTimeOnStop", True),
            ("publish_info.inputs:topicName", "camera_info"),
            ("publish_info.inputs:frameId", FRAME_ID),
            ("publish_info.inputs:nodeNamespace", NAMESPACE),
        ],
        keys.CONNECT: [
            ("tick.outputs:tick", "run_one_frame.inputs:execIn"),
            ("run_one_frame.outputs:step", "render_product.inputs:execIn"),
            ("render_product.outputs:execOut", "publish_rgb.inputs:execIn"),
            ("render_product.outputs:execOut", "publish_depth.inputs:execIn"),
            ("render_product.outputs:execOut", "publish_info.inputs:execIn"),
            ("render_product.outputs:renderProductPath", "publish_rgb.inputs:renderProductPath"),
            ("render_product.outputs:renderProductPath", "publish_depth.inputs:renderProductPath"),
            ("render_product.outputs:renderProductPath", "publish_info.inputs:renderProductPath"),
            ("context.outputs:context", "publish_rgb.inputs:context"),
            ("context.outputs:context", "publish_depth.inputs:context"),
            ("context.outputs:context", "publish_info.inputs:context"),
        ],
    },
)
# camera relationship set through USD (works on every Isaac version)
stage.GetPrimAtPath(GRAPH + "/render_product").GetRelationship("inputs:cameraPrim").SetTargets([Sdf.Path(CAM)])

# --- TF: published by mapping.launch.py. Undo the earlier version of this script, which added the
# mast to Isaac's TF graph (it would publish a second, conflicting mast_camera frame once reloaded).
tf = stage.GetPrimAtPath(TF_NODE)
if tf:
    rel = tf.GetRelationship("inputs:targetPrims")
    targets = rel.GetTargets()
    if any(str(t) == MAST for t in targets):
        rel.SetTargets([t for t in targets if str(t) != MAST])
        print(f"TF: removed {MAST} from Isaac's TF graph (TF now comes from mapping.launch.py)")

print(f"mast camera at x={X} z={Z} m (chassis_link), tilted {TILT_DEG} deg down, {WIDTH}x{HEIGHT}")
print("topics after Play: /mast_camera/image_raw, /mast_camera/depth, /mast_camera/camera_info")
print("now press Ctrl+S to save office_carter.usd")
