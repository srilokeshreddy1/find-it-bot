"""Isaac Office asset name -> object class (ground truth for the 3D object map).

Names are split at CamelCase / '_' / digits ("SM_TableWorkSecurity_12" -> {sm, table, work, security}).
Rules are checked in order; the first match wins. Built from the real asset names of the
Office scene (data/gt_objects.json, Day 4).
"""

from __future__ import annotations

import re

IGNORE = {"mouse", "mousepad", "tablet", "sign", "mounting", "papercase", "case", "handle"}

# (class, required tokens: any of them) in priority order
RULES = [
    ("lamp", {"lamp"}),
    ("chair", {"chair"}),
    ("sofa", {"sofa", "couch", "armchair"}),
    ("computer monitor", {"monitor", "screen"}),
    ("television", {"tv", "television"}),
    ("keyboard", {"keyboard"}),
    ("computer tower", {"pc", "cpu"}),
    # work / reception / secretary / information tables are desks; round, coffee and plain tables are tables
    ("desk", {"desk", "work", "working", "reception", "workstation"}),
    ("table", {"table"}),
    ("potted plant", {"plant", "planter", "flower"}),
    ("trash can", {"trash", "trashcan", "garbage", "wastebasket"}),
    ("bookshelf", {"bookcase", "bookshelf"}),
    ("cabinet", {"cabinet", "cupboard", "locker", "drawer"}),
    ("whiteboard", {"whiteboard"}),
    ("clock", {"clock"}),
    ("cup", {"cup", "mug", "coffeetogo"}),
    ("coffee machine", {"espresso", "coffeemachine"}),
    ("sink", {"sink", "washbasin"}),
    ("fire extinguisher", {"extinguisher"}),
    ("printer", {"printer", "copier"}),
    ("bottle", {"bottle"}),
    ("book", {"book", "books", "booksset"}),
    ("elevator door", {"elevator", "lift"}),
    ("door", {"door", "doors"}),
]
STRUCTURE = {"door", "elevator door"}
# classes the detector is asked for and that are big enough to map (used for the headline score);
# cups, bottles, books, keyboards and mice are too small for a 5 cm map seen from > 1 m
MAIN = {"chair", "sofa", "computer monitor", "television", "desk", "table", "potted plant", "trash can",
        "bookshelf", "cabinet", "whiteboard", "clock", "sink", "fire extinguisher", "printer",
        "computer tower", "lamp"}


def tokens(name: str) -> set[str]:
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    toks = [t.lower() for t in re.split(r"[^A-Za-z]+", name) if t]
    joined = {a + b for a, b in zip(toks, toks[1:])}          # "Coffee To Go" -> coffeeto, togo; "Mouse Pad"
    joined |= {a + b + c for a, b, c in zip(toks, toks[1:], toks[2:])}   # coffeetogo
    return set(toks) | joined


def classify_name(name: str) -> str | None:
    t = tokens(name)
    if t & IGNORE:
        return None
    if {"book", "shelf"} <= t:
        return "bookshelf"
    if "coffee" in t and "table" in t:
        return "table"
    for cls, words in RULES:
        if t & words:
            return cls
    return None
