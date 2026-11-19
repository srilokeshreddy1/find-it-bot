"""Read-only: dump Nova Carter's cameras and ROS OmniGraphs (to add a mast camera the same way).

Run inside Isaac Sim with office_carter.usd open and STOPPED:
    Window -> Script Editor, paste and press Ctrl+Enter:
    exec(open('/home/sri-lokesh-reddy/find-it-bot/tools/inspect_cameras.py').read())

Writes ~/find-it-bot/data/camera_inspect.txt (send that file) and prints a short summary.
Changes nothing in the scene.
"""

import os

import omni.usd
from pxr import Usd, UsdGeom

ROBOT = "/World/Nova_Carter_ROS"
OUT = os.path.expanduser("~/find-it-bot/data/camera_inspect.txt")

stage = omni.usd.get_context().get_stage()
xc = UsdGeom.XformCache(Usd.TimeCode.Default())
robot = stage.GetPrimAtPath(ROBOT)
chassis = stage.GetPrimAtPath(ROBOT + "/chassis_link")
lines = []


def rel_pose(prim, ref):
    """Pose of prim in ref's frame: translation (m) and quaternion (w, x, y, z)."""
    m = xc.GetLocalToWorldTransform(prim) * xc.GetLocalToWorldTransform(ref).GetInverse()
    t = m.ExtractTranslation()
    q = m.RemoveScaleShear().ExtractRotationQuat()
    im = q.GetImaginary()
    return [round(v, 4) for v in t], [round(q.GetReal(), 4)] + [round(v, 4) for v in im]


def val(a):
    try:
        v = a.Get()
    except Exception as e:  # noqa: BLE001
        return f"<{e}>"
    s = str(v)
    return s if len(s) < 160 else s[:160] + "..."


lines.append(f"metersPerUnit {UsdGeom.GetStageMetersPerUnit(stage)}")
lines.append(f"robot world position: {xc.GetLocalToWorldTransform(robot).ExtractTranslation()}")
lines.append("")
lines.append("== CAMERAS (pose relative to chassis_link) ==")
cams = []
for prim in Usd.PrimRange(robot):
    if prim.IsA(UsdGeom.Camera):
        cams.append(prim)
        cam = UsdGeom.Camera(prim)
        t, q = rel_pose(prim, chassis)
        tr, qr = rel_pose(prim, robot)
        lines.append(f"{prim.GetPath()}")
        lines.append(f"   rel chassis_link: t={t} q(wxyz)={q}")
        lines.append(f"   rel robot root : t={tr} q(wxyz)={qr}")
        for name in ("projection", "focalLength", "horizontalAperture", "verticalAperture", "clippingRange"):
            a = prim.GetAttribute(name)
            if a and a.HasValue():
                lines.append(f"   {name} = {val(a)}")
        for a in prim.GetAttributes():
            n = a.GetName()
            if ("projection" in n.lower() or "fisheye" in n.lower()) and a.HasValue():
                lines.append(f"   {n} = {val(a)}")

lines.append("")
lines.append("== XFORM FRAMES UNDER chassis_link/sensors (for TF names) ==")
sensors = stage.GetPrimAtPath(ROBOT + "/chassis_link/sensors")
if sensors:
    for prim in Usd.PrimRange(sensors):
        if prim.GetTypeName() == "Xform":
            t, q = rel_pose(prim, chassis)
            lines.append(f"{prim.GetPath()}  t={t} q={q}")

lines.append("")
lines.append("== OMNIGRAPHS (node types and inputs) ==")
for prim in Usd.PrimRange(stage.GetPrimAtPath("/World")):
    if prim.GetTypeName() == "OmniGraph":
        lines.append(f"GRAPH {prim.GetPath()}")
        for node in prim.GetChildren():
            ntype = node.GetAttribute("node:type")
            lines.append(f"   NODE {node.GetName()}  type={val(ntype) if ntype else node.GetTypeName()}")
            for a in node.GetAttributes():
                n = a.GetName()
                if n.startswith("inputs:") and a.HasValue():
                    lines.append(f"      {n} = {val(a)}")
            for r in node.GetRelationships():
                if r.GetName().startswith("inputs:"):
                    lines.append(f"      {r.GetName()} -> {[str(p) for p in r.GetTargets()]}")
            for a in node.GetAttributes():
                if a.GetName().startswith("inputs:") and a.GetConnections():
                    lines.append(f"      {a.GetName()} <= {[str(p) for p in a.GetConnections()]}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print(f"{len(cams)} cameras under {ROBOT}:")
for c in cams:
    print("  ", c.GetPath(), rel_pose(c, chassis)[0])
print(f"full dump -> {OUT} ({len(lines)} lines)")
