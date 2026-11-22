"""Ask the scene graph a question, without the robot: which goal would the robot drive to?

    python findit_core/scripts/ask.py data/scene_graph/scene_graph.json "the screen on the desk" \
        "where would people have a meeting?" "find a coffee mug" --llm --4bit [--grid data/maps/office_run6.npz]

Prints the goal (type, objects / rooms, reason, LLM or matcher) and, with --grid, where the robot
would stand. Without --llm only the rule-based matcher runs (the "no LLM" ablation).
"""

from __future__ import annotations

import argparse
import json
import time

from findit_core.exploration.goals import approach_poses, clearance_map, room_pose
from findit_core.reasoning import resolve
from findit_core.scene_graph import Grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_graph")
    ap.add_argument("queries", nargs="+")
    ap.add_argument("--llm", action="store_true", help="use the local VLM as the reasoner")
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--grid", help="2D map .npz: also print where the robot would stand")
    a = ap.parse_args()
    graph = json.load(open(a.scene_graph))
    objs = {o["id"]: o for o in graph["objects"]}
    rooms = {r["id"]: r for r in graph["rooms"]}
    llm = None
    if a.llm:
        from findit_core.reasoning.vlm import VLM
        llm = VLM(a.model, four_bit=a.four_bit)
        print(f"{a.model}{' (4-bit)' if a.four_bit else ''} loaded in {llm.load_s:.0f} s, {llm.gpu_gib():.1f} GiB")
    g = Grid.load(a.grid) if a.grid else None
    clear = clearance_map(g, graph["objects"]) if g is not None else None
    for q in a.queries:
        t = time.perf_counter()
        goal = resolve(q, graph, llm)
        dt = time.perf_counter() - t
        print(f'\n"{q}"  ({dt:.1f} s, {goal["source"]})')
        print(f"  {goal['type']}: {goal['reason']}")
        for i in goal["object_ids"][:3]:
            o = objs[i]
            r = rooms.get(o.get("room"), {})
            pose = ""
            if g is not None:
                p = approach_poses(g, o, clear=clear)
                pose = f" -> stand at ({p[0][0]:.1f}, {p[0][1]:.1f})" if p else " -> no free spot near it"
            print(f"  object #{i} {o['label']} in room {o.get('room')} {r.get('name', '')} "
                  f"at ({o['centroid'][0]:.1f}, {o['centroid'][1]:.1f}){pose}")
        for i in goal["room_ids"][:4]:
            r = rooms[i]
            pose = ""
            if g is not None and goal["type"] != "object":
                p = room_pose(g, r, clear=clear)
                pose = f" -> stand at ({p[0]:.1f}, {p[1]:.1f})" if p else ""
            print(f"  room {i} {r['name']}{' (not entered)' if r.get('visited') is False else ''}{pose}")
        if goal["type"] == "search":
            print(f"  look for: {goal['target']}")
    if llm:
        print(f"\npeak GPU {llm.gpu_gib():.1f} GiB")


if __name__ == "__main__":
    main()
