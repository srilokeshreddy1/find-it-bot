"""Turn a text query into a navigation goal, using the scene graph.

Three query tiers (project plan):
  1. object       "a sofa", "the fire extinguisher"            -> objects of that class
  2. relational   "the screen on the desk", "the plant in the lounge"
                                                              -> objects filtered by relations / room
  3. abstract     "where would people have a meeting?"        -> a room
  + not in the map ("a coffee mug")                           -> rooms to search, most likely first

Goal schema (fixed, as in the plan):
  {"type": "object" | "room" | "search", "object_ids": [...], "room_ids": [...],
   "target": "<object word to look for>", "reason": "...", "source": "llm" | "matcher"}

`resolve()` asks the local LLM/VLM with a compact text version of the scene graph and checks its
answer against the graph (ids must exist, objects must match); `match()` is the rule-based fallback
(and the "no LLM" ablation).
"""

from __future__ import annotations

import json
import re

# words people use -> labels in the map
SYNONYMS = {
    "couch": "sofa", "settee": "sofa",
    "monitor": "screen", "computer monitor": "screen", "tv": "screen", "television": "screen", "display": "screen",
    "screen": "screen",
    "bin": "trash can", "rubbish bin": "trash can", "waste bin": "trash can", "garbage can": "trash can",
    "trash": "trash can", "dustbin": "trash can",
    "plant": "potted plant", "flower": "potted plant", "flowers": "potted plant",
    "table": "desk", "workstation": "desk", "desk": "desk",
    "bookcase": "bookshelf", "shelf": "bookshelf", "shelves": "bookshelf",
    "extinguisher": "fire extinguisher",
    "seat": "chair", "office chair": "chair", "armchair": "chair",
    "pc": "computer tower", "computer": "computer tower",
    "lift": "elevator door", "elevator": "elevator door",
}
# map labels that count as the same class (YOLO-World can't tell monitor from TV; desk = table)
CLASS_OF = {"television": "screen", "computer monitor": "screen", "table": "desk", "office chair": "chair"}

# activities / places -> room names (tier 3 without an LLM)
ACTIVITY_ROOMS = [
    (("cook", "kitchen", "coffee", "eat", "lunch", "snack", "fridge"), ("kitchen", "lounge")),
    (("meeting", "meet", "conference", "discuss", "presentation"), ("meeting room",)),
    (("toilet", "bathroom", "restroom", "wash hands", "wc"), ("toilet",)),
    (("relax", "rest", "sit down", "lounge", "wait", "waiting"), ("lounge", "lobby", "reception")),
    (("reception", "visitor", "front desk", "check in", "welcome"), ("reception", "lobby")),
    (("stairs", "staircase", "downstairs", "upstairs", "floor below"), ("staircase",)),
    (("work", "desk work", "computer work", "office"), ("open office", "private office", "office")),
    (("corridor", "hallway", "hall"), ("corridor",)),
]


def norm_class(label: str) -> str:
    label = label.lower().strip()
    return CLASS_OF.get(label, SYNONYMS.get(label, label))


def objects(graph):
    return [o for o in graph["objects"] if o.get("kind", "object") == "object"]


def rooms_by_id(graph):
    return {r["id"]: r for r in graph["rooms"]}


# --------------------------------------------------------------------------------------- matcher
def _find_classes(text: str, known: set[str]) -> list[tuple[int, str]]:
    """(position, class) of every object word in the text, longest phrases first."""
    text = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    vocab = {**{k: v for k, v in SYNONYMS.items()}, **{c: c for c in known}}
    found, taken = [], [False] * len(text)
    for phrase in sorted(vocab, key=len, reverse=True):
        for m in re.finditer(rf"(?<=[ ]){re.escape(phrase)}s?(?=[ ])", text):
            if not any(taken[m.start():m.end()]):
                found.append((m.start(), vocab[phrase]))
                for i in range(m.start(), m.end()):
                    taken[i] = True
    return sorted(found)


def _room_word(text: str, graph) -> list[int]:
    t = text.lower()
    hits = [r["id"] for r in graph["rooms"] if r["name"] and re.search(rf"\b{re.escape(r['name'])}\b", t)]
    m = re.search(r"\broom (\d+)\b", t)
    if m and int(m.group(1)) in rooms_by_id(graph):
        hits.append(int(m.group(1)))
    return hits


def _rank(objs):
    return sorted(objs, key=lambda o: -(o.get("best_score", 0) * min(o.get("n_views", 1), 20)))


def match(query: str, graph: dict, robot_xy=None) -> dict:
    """Rule-based resolver: object words + 'on/near/in' + activity words. Also the no-LLM ablation."""
    objs = objects(graph)
    known = {norm_class(o["label"]) for o in objs}
    classes = _find_classes(query, known | set(SYNONYMS.values()))
    rels = {o["id"]: o for o in objs}
    on = [(r["subject"], r["object"]) for r in graph.get("relations", []) if r["relation"] == "on"]
    near = [(r["subject"], r["object"]) for r in graph.get("relations", []) if r["relation"] == "near"]
    room_ids = _room_word(query, graph)

    if classes:
        target = classes[0][1]
        cands = [o for o in objs if norm_class(o["label"]) == target]
        why = [f"objects labelled {target}"]
        # relation to a second object word: "the screen ON the desk", "the chair NEAR the sofa"
        if len(classes) > 1:
            other = classes[1][1]
            between = query.lower()[classes[0][0]:classes[1][0]]
            lab = lambda i: norm_class(rels[i]["label"]) if i in rels else None
            on_ok = {a for a, b in on if lab(b) == other}                       # A on B
            near_ok = {a for a, b in near if lab(b) == other} | {b for a, b in near if lab(a) == other}
            if re.search(r"\b(on|on top of|above)\b", between):
                ok = on_ok
            elif re.search(r"\b(near|next to|beside|by|close to)\b", between):
                ok = near_ok
            else:
                ok = on_ok | near_ok
            if ok:
                cands = [o for o in cands if o["id"] in ok]
                why.append(f"related to a {other}")
        if room_ids:
            in_room = [o for o in cands if o.get("room") in room_ids]
            if in_room:
                cands = in_room
                why.append(f"in room {room_ids}")
        if cands:
            return {"type": "object", "object_ids": [o["id"] for o in _rank(cands)][:5], "room_ids": room_ids,
                    "target": target, "reason": ", ".join(why), "source": "matcher"}
        return {"type": "search", "object_ids": [], "room_ids": _search_rooms(target, graph),
                "target": target, "reason": f"no {target} in the map yet", "source": "matcher"}

    q = query.lower()
    thing = re.match(r"\s*(find|bring|fetch|get|look for|search for|where is|where's|where are|show me)\b", q)
    word = re.sub(r"^\s*(find|bring me|bring|fetch|get|look for|search for|where is|where's|where are|show me)"
                  r"\s+(the|a|an|my|some)?\s*", "", q).strip(" ?.")
    likely = []
    for words, names in ACTIVITY_ROOMS:
        if any(re.search(rf"\b{w}", q) for w in words):
            likely = [r["id"] for n in names for r in graph["rooms"] if r["name"] == n]
            if likely and not thing:
                return {"type": "room", "object_ids": [], "room_ids": likely, "target": names[0],
                        "reason": f"'{names[0]}' fits the request", "source": "matcher"}
            break
    if room_ids and not thing:
        return {"type": "room", "object_ids": [], "room_ids": room_ids, "target": "",
                "reason": "room named in the request", "source": "matcher"}
    # a thing that is not in the map: look for it, likely rooms first, then the rest
    order = likely + [i for i in room_ids + _search_rooms(word, graph) if i not in likely]
    return {"type": "search", "object_ids": [], "room_ids": list(dict.fromkeys(order)), "target": word,
            "reason": "not in the map" + (" (likely rooms first)" if likely else ""), "source": "matcher"}


def _search_rooms(target: str, graph) -> list[int]:
    entered = [r for r in graph["rooms"] if r.get("visited") is not False]
    return [r["id"] for r in sorted(entered, key=lambda r: -len(r.get("objects", [])))]


# ------------------------------------------------------------------------------------------- LLM
def graph_text(graph: dict, max_objects: int = 200) -> str:
    """Compact scene graph for the prompt (~2-3k tokens for the office)."""
    lines = ["ROOMS (id, name, size, whether the robot can enter):"]
    for r in graph["rooms"]:
        cap = f" - {r['caption']}" if r.get("caption") else ""
        ent = "" if r.get("visited") is not False else ", closed/not entered"
        lines.append(f"R{r['id']} {r['name']} ({r['area_m2']:.0f} m2{ent}){cap}")
    on = {}
    for rel in graph.get("relations", []):
        if rel["relation"] == "on":
            on[rel["subject"]] = rel["object"]
    objs = {o["id"]: o for o in objects(graph)}
    lines.append("OBJECTS (id, label, room, what it stands on):")
    for o in sorted(objs.values(), key=lambda o: (o.get("room") or 0, o["label"]))[:max_objects]:
        s = f"#{o['id']} {o['label']} in R{o.get('room')}"
        if o["id"] in on and on[o["id"]] in objs:
            s += f", on #{on[o['id']]} {objs[on[o['id']]]['label']}"
        lines.append(s)
    return "\n".join(lines)


PROMPT = """You control a robot in a building. Its map:

{graph}

Request: "{query}"

Decide the goal. Reply with JSON only:
{{"type": "object" | "room" | "search",
 "object_ids": [ids of objects that satisfy the request, best first; [] if none],
 "room_ids": [ids of rooms: the room to go to (type room) or the rooms to search, most likely first],
 "target": "<the object or place to look for, one or two words>",
 "reason": "<one short sentence>"}}
Rules: "object" if objects in the map match the request (respect "on", "in room", "near").
"room" if the request is about a place or an activity. "search" if the object is not in the map:
list the rooms where it would most likely be. Only use ids from the map."""


def _parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def validate(ans, graph: dict):
    """Keep only ids that exist; None if the answer is unusable."""
    if not isinstance(ans, dict) or ans.get("type") not in ("object", "room", "search"):
        return None
    oids = {o["id"] for o in objects(graph)}
    rids = set(rooms_by_id(graph))
    toint = lambda xs: [int(x) for x in (xs or []) if str(x).lstrip("#R").isdigit()]
    goal = {"type": ans["type"],
            "object_ids": [i for i in toint([str(x).lstrip("#") for x in ans.get("object_ids") or []]) if i in oids],
            "room_ids": [i for i in toint([str(x).lstrip("R") for x in ans.get("room_ids") or []]) if i in rids],
            "target": str(ans.get("target", "")).strip().lower(), "reason": str(ans.get("reason", "")),
            "source": "llm"}
    if goal["type"] == "object" and not goal["object_ids"]:
        return None
    if goal["type"] in ("room", "search") and not goal["room_ids"]:
        return None
    return goal


def resolve(query: str, graph: dict, llm=None, log=None) -> dict:
    """LLM first (if given), checked against the graph; the matcher if the LLM fails or disagrees badly."""
    rule = match(query, graph)
    if llm is None:
        return _with_search(rule, graph)
    raw = llm.ask([], PROMPT.format(graph=graph_text(graph), query=query), max_new_tokens=160)
    goal = validate(_parse_json(raw), graph)
    if log:
        log(f"LLM: {raw.strip()[:300]}")
    if goal is None:
        rule["reason"] += " (LLM answer unusable)"
        return _with_search(rule, graph)
    objs = {o["id"]: o for o in objects(graph)}
    if rule["type"] == "object":
        # the request names an object class: that class is the target, whatever word the LLM used
        # (it said "desk" for "the screen on the desk"); its objects must be of that class and, if the
        # request has a relation ("on the desk", "in the lounge"), satisfy it as the matcher found
        target = rule["target"]
        same = [i for i in goal["object_ids"] if norm_class(objs[i]["label"]) == target]
        if "related to" in rule["reason"] or "in room" in rule["reason"]:
            same = [i for i in same if i in set(rule["object_ids"])]
        if not same:
            rule["reason"] += " (LLM picked other objects)"
            return _with_search(rule, graph)
        goal.update(type="object", object_ids=same, target=target)
    elif rule["type"] == "room" and rule["target"]:
        # a room named after the activity exists ("meeting room"): rules first, the LLM's rooms after
        goal.update(type="room", room_ids=list(dict.fromkeys(rule["room_ids"] + goal["room_ids"])),
                    target=rule["target"], reason=f"{rule['reason']}; LLM: {goal['reason']}")
    return _with_search(goal, graph)


def _with_search(goal: dict, graph: dict) -> dict:
    """Rooms to search if every candidate object fails the check on arrival (a guess like "cup" for
    "coffee mug" that turns out wrong): the goal's rooms first, then the rest."""
    word = goal["target"]
    goal["search_rooms"] = list(dict.fromkeys(goal["room_ids"] + _search_rooms(word, graph))) \
        if goal["type"] != "room" else goal["room_ids"]
    return goal
