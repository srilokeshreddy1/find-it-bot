"""Prompt vocabularies for the detector (and for CLIP re-labelling of mapped objects)."""

OFFICE_OBJECTS = [
    "chair", "office chair", "desk", "table", "computer monitor", "keyboard", "computer tower",
    "sofa", "potted plant", "trash can", "bookshelf", "cabinet", "whiteboard", "television", "clock",
    "coffee machine", "sink", "fire extinguisher", "printer", "lamp", "cup", "bottle", "book",
]

# "Catch" words: parts of the building that otherwise get the nearest object word
# (lift doors became "bookshelf"). Doors and lifts are kept as structure (room landmarks for
# the scene graph); walls, windows and glass only soak up false matches.
STRUCTURE = ["door", "elevator door", "wall", "window", "glass partition"]

OFFICE_PROMPTS = OFFICE_OBJECTS + STRUCTURE

WAREHOUSE_PROMPTS = ["forklift", "cardboard box", "barrel", "pallet", "shelf", "fire extinguisher",
                     "trash bin", "crate", "bucket", "ladder", "chair", "table"]

CLIP_TEMPLATE = "a photo of a {}"
