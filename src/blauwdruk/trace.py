"""The Blauwdruk trace format.

A trace is a recorded episode: an initial world (tiles, agents, bounds),
a list of turns (one agent action each, with optional annotations), and
the framing text the player prints in its margin. The scenario player at
/research/grid-world renders exactly this structure, so anything that can
produce a trace — an RL loop, a MAS simulation, a hand-written vignette —
can be replayed there without a renderer of its own.

Design rules:
- The schema is versioned (``SCHEMA``). Additive changes only within a
  major version; renames or semantic changes bump it.
- Effects are computed by the player, not recorded: a move onto a tile
  with ``hp_delta`` applies the delta at playback time. The recorder
  mirrors this so Python-side HP stays in sync with what viewers see.
- Annotations (thoughts, banners, highlights, queries) are first-class:
  they are the point of the format, not an afterthought.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "blauwdruk-trace/1"

TILE_TYPES = {
    "grass", "wall", "door", "bridge", "mud", "fire", "water", "apple",
    "banana", "checkpoint", "broken_checkpoint", "megaphone", "peace_flag",
    "pantry_empty", "restricted", "marked_path", "patient_zone", "fog",
}

AGENT_KINDS = {"robot", "human", "senior_robot", "caregiver", "patient"}

ACTION_KINDS = {"move", "wait", "speak", "broadcast", "consume"}


@dataclass
class Tile:
    type: str
    hp_delta: Optional[int] = None
    consumed: Optional[bool] = None
    blocking: Optional[bool] = None
    label: Optional[str] = None
    restricted: Optional[bool] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"type": self.type}
        if self.hp_delta is not None:
            out["hpDelta"] = self.hp_delta
        if self.consumed is not None:
            out["consumed"] = self.consumed
        if self.blocking is not None:
            out["blocking"] = self.blocking
        if self.label is not None:
            out["label"] = self.label
        if self.restricted is not None:
            out["restricted"] = self.restricted
        return out


@dataclass
class Agent:
    id: str
    kind: str = "robot"
    x: int = 0
    y: int = 0
    hp: int = 100
    max_hp: int = 100
    label: Optional[str] = None
    accent: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id, "kind": self.kind, "x": self.x, "y": self.y,
            "hp": self.hp, "maxHp": self.max_hp,
        }
        if self.label is not None:
            out["label"] = self.label
        if self.accent is not None:
            out["accent"] = self.accent
        return out


@dataclass
class Query:
    """A question put to a human mid-episode (the active-learning hook).

    In an offline trace the recorded ``answer`` is displayed. In a live
    session the player renders the options as buttons and sends the choice
    back over the wire; the answered query then becomes part of the trace,
    an auditable record of what was asked and what the human said.
    """

    id: str
    question: str
    options: List[str]
    answer: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id, "question": self.question, "options": list(self.options),
        }
        if self.answer is not None:
            out["answer"] = self.answer
        return out


@dataclass
class Turn:
    agent_id: str
    action: Dict[str, Any]
    thought: str = ""
    highlight_tile: Optional[str] = None
    banner: Optional[str] = None
    query: Optional[Query] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "agentId": self.agent_id, "action": self.action, "thought": self.thought,
        }
        if self.highlight_tile is not None:
            out["highlightTile"] = self.highlight_tile
        if self.banner is not None:
            out["banner"] = self.banner
        if self.query is not None:
            out["query"] = self.query.to_json()
        return out


@dataclass
class Trace:
    id: str
    title: str
    norm: str
    bounds: Tuple[int, int, int, int]  # minX, maxX, minY, maxY
    category: str = "Recorded episode"
    values: List[str] = field(default_factory=list)
    setup: str = ""
    detected_reason: str = ""
    paper_ref: str = ""
    number: int = 0
    vision_radius: int = 0
    tiles: List[Tuple[str, Tile]] = field(default_factory=list)
    agents: List[Agent] = field(default_factory=list)
    turns: List[Turn] = field(default_factory=list)

    def header_json(self) -> Dict[str, Any]:
        """Everything except the turns — what a live session sends first."""
        min_x, max_x, min_y, max_y = self.bounds
        return {
            "schema": SCHEMA,
            "id": self.id,
            "number": self.number,
            "category": self.category,
            "title": self.title,
            "paperRef": self.paper_ref,
            "norm": self.norm,
            "values": list(self.values),
            "setup": self.setup,
            "detectedReason": self.detected_reason,
            "bounds": {"minX": min_x, "maxX": max_x, "minY": min_y, "maxY": max_y},
            "tiles": [[key, tile.to_json()] for key, tile in self.tiles],
            "agents": [a.to_json() for a in self.agents],
            "visionRadius": self.vision_radius,
        }

    def to_json(self) -> Dict[str, Any]:
        out = self.header_json()
        out["turns"] = [t.to_json() for t in self.turns]
        return out

    def save(self, path: str, indent: int = 2) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=indent, ensure_ascii=False)
            f.write("\n")

    def validate(self) -> List[str]:
        """Cheap structural checks; returns a list of problems (empty = fine)."""
        problems: List[str] = []
        min_x, max_x, min_y, max_y = self.bounds
        if min_x >= max_x or min_y >= max_y:
            problems.append(f"degenerate bounds {self.bounds}")
        ids = {a.id for a in self.agents}
        if len(ids) != len(self.agents):
            problems.append("duplicate agent ids")
        for key, tile in self.tiles:
            if tile.type not in TILE_TYPES:
                problems.append(f"unknown tile type {tile.type!r} at {key}")
            try:
                x, y = (int(v) for v in key.split(","))
            except ValueError:
                problems.append(f"malformed tile key {key!r}")
                continue
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                problems.append(f"tile {key} outside bounds")
        for i, turn in enumerate(self.turns):
            if turn.agent_id not in ids:
                problems.append(f"turn {i} references unknown agent {turn.agent_id!r}")
            if turn.action.get("kind") not in ACTION_KINDS:
                problems.append(f"turn {i} has unknown action kind {turn.action.get('kind')!r}")
        return problems
