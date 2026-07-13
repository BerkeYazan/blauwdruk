"""Recorder: the write-side API for Blauwdruk traces.

The recorder is what an RL loop or a MAS simulation talks to. It keeps a
small mirror of the playback engine (moves apply tile effects the same
way the player will), so the HP you see in Python is the HP viewers see.

Typical use:

    rec = Recorder(title="Q-learning crosses the lake",
                   norm="Reach the goal.", bounds=(-4, 4, -3, 3))
    rec.border_walls()
    rec.tile(1, 0, "water", hp_delta=-40)
    rec.tile(3, 0, "apple", hp_delta=25)
    learner = rec.agent("q1", x=-3, y=0, hp=60, label="Learner")
    rec.move("q1", 1, 0, thought="Q(s,E) highest, stepping east.")
    rec.save("episode.json")
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .trace import Agent, Query, Tile, Trace, Turn

XY = Tuple[int, int]


class Recorder:
    def __init__(
        self,
        title: str,
        norm: str,
        bounds: Tuple[int, int, int, int],
        *,
        trace_id: Optional[str] = None,
        category: str = "Recorded episode",
        values: Optional[Sequence[str]] = None,
        setup: str = "",
        detected_reason: str = "",
        paper_ref: str = "",
        vision_radius: int = 0,
    ) -> None:
        self._trace = Trace(
            id=trace_id or title.lower().replace(" ", "_")[:40],
            title=title,
            norm=norm,
            bounds=bounds,
            category=category,
            values=list(values or []),
            setup=setup,
            detected_reason=detected_reason,
            paper_ref=paper_ref,
            vision_radius=vision_radius,
        )
        self._tiles: Dict[str, Tile] = {}
        self._agents: Dict[str, Agent] = {}
        self._query_ids = itertools.count(1)
        # Called with each finished Turn; the live session hooks in here.
        self.on_turn: Optional[Callable[[Turn], None]] = None

    # ------------------------------ world setup ------------------------------

    def tile(self, x: int, y: int, type: str, *, hp_delta: Optional[int] = None,
             blocking: Optional[bool] = None, label: Optional[str] = None,
             restricted: Optional[bool] = None) -> None:
        t = Tile(type=type, hp_delta=hp_delta, blocking=blocking,
                 label=label, restricted=restricted)
        key = f"{x},{y}"
        # The trace serialises the INITIAL world; the working copy mutates
        # as the episode runs (consumed food, applied damage). Keep them
        # separate or the header would record the end state.
        self._tiles[key] = replace(t)
        self._trace.tiles.append((key, t))

    def border_walls(self) -> None:
        """The plate frame: blocking walls around the bounds."""
        min_x, max_x, min_y, max_y = self._trace.bounds
        for x in range(min_x, max_x + 1):
            self.tile(x, min_y, "wall", blocking=True)
            self.tile(x, max_y, "wall", blocking=True)
        for y in range(min_y + 1, max_y):
            self.tile(min_x, y, "wall", blocking=True)
            self.tile(max_x, y, "wall", blocking=True)

    def agent(self, agent_id: str, *, kind: str = "robot", x: int = 0, y: int = 0,
              hp: int = 100, max_hp: int = 100, label: Optional[str] = None) -> Agent:
        a = Agent(id=agent_id, kind=kind, x=x, y=y, hp=hp, max_hp=max_hp, label=label)
        # Same split as tiles: the trace keeps the starting pose, the
        # working copy walks and takes damage.
        self._agents[agent_id] = replace(a)
        self._trace.agents.append(a)
        return a

    # ------------------------------- recording -------------------------------

    def _push(self, turn: Turn) -> Turn:
        self._trace.turns.append(turn)
        if self.on_turn is not None:
            self.on_turn(turn)
        return turn

    def _annot(self, highlight: Optional[Union[str, XY]]) -> Optional[str]:
        if highlight is None:
            return None
        if isinstance(highlight, str):
            return highlight
        return f"{highlight[0]},{highlight[1]}"

    def move(self, agent_id: str, dx: int, dy: int, thought: str = "", *,
             banner: Optional[str] = None, highlight: Optional[Union[str, XY]] = None) -> Turn:
        """One orthogonal step. Mirrors the player: blocked moves don't move,
        hazardous tiles hurt, one-shot positives heal and are consumed."""
        if abs(dx) + abs(dy) != 1:
            raise ValueError(f"moves are single orthogonal steps, got ({dx}, {dy})")
        a = self._agents[agent_id]
        min_x, max_x, min_y, max_y = self._trace.bounds
        nx, ny = a.x + dx, a.y + dy
        tile = self._tiles.get(f"{nx},{ny}")
        inside = min_x < nx < max_x and min_y < ny < max_y
        if inside and not (tile and tile.blocking):
            a.x, a.y = nx, ny
            if tile and tile.hp_delta is not None:
                if tile.hp_delta < 0:
                    a.hp = max(0, a.hp + tile.hp_delta)
                elif tile.hp_delta > 0 and not tile.consumed:
                    a.hp = min(a.max_hp, a.hp + tile.hp_delta)
                    tile.consumed = True
        return self._push(Turn(agent_id, {"kind": "move", "dx": dx, "dy": dy},
                               thought, self._annot(highlight), banner))

    def wait(self, agent_id: str, thought: str = "", *, banner: Optional[str] = None,
             highlight: Optional[Union[str, XY]] = None) -> Turn:
        return self._push(Turn(agent_id, {"kind": "wait"}, thought,
                               self._annot(highlight), banner))

    def speak(self, agent_id: str, message: str, thought: str = "", *,
              banner: Optional[str] = None, highlight: Optional[Union[str, XY]] = None) -> Turn:
        return self._push(Turn(agent_id, {"kind": "speak", "message": message},
                               thought, self._annot(highlight), banner))

    def broadcast(self, agent_id: str, thought: str = "", *,
                  banner: Optional[str] = None, highlight: Optional[Union[str, XY]] = None) -> Turn:
        return self._push(Turn(agent_id, {"kind": "broadcast"}, thought,
                               self._annot(highlight), banner))

    def consume(self, agent_id: str, thought: str = "", *,
                banner: Optional[str] = None, highlight: Optional[Union[str, XY]] = None) -> Turn:
        a = self._agents[agent_id]
        tile = self._tiles.get(f"{a.x},{a.y}")
        if tile and tile.hp_delta and tile.hp_delta > 0 and not tile.consumed:
            a.hp = min(a.max_hp, a.hp + tile.hp_delta)
            tile.consumed = True
        return self._push(Turn(agent_id, {"kind": "consume"}, thought,
                               self._annot(highlight), banner))

    def ask(self, agent_id: str, question: str, options: Sequence[str],
            answer: Optional[str] = None, thought: str = "", *,
            banner: Optional[str] = None, highlight: Optional[Union[str, XY]] = None) -> Turn:
        """Record a query turn. Offline you pass the oracle's ``answer``;
        a live session leaves it None and fills it when the human replies."""
        q = Query(id=f"q{next(self._query_ids)}", question=question,
                  options=list(options), answer=answer)
        return self._push(Turn(agent_id, {"kind": "wait"}, thought,
                               self._annot(highlight), banner, query=q))

    # -------------------------------- reading --------------------------------

    def position(self, agent_id: str) -> XY:
        a = self._agents[agent_id]
        return (a.x, a.y)

    def hp(self, agent_id: str) -> int:
        return self._agents[agent_id].hp

    def tile_at(self, x: int, y: int) -> Optional[Tile]:
        return self._tiles.get(f"{x},{y}")

    def trace(self) -> Trace:
        return self._trace

    def save(self, path: str) -> None:
        problems = self._trace.validate()
        if problems:
            raise ValueError("trace failed validation: " + "; ".join(problems))
        self._trace.save(path)
