"""Gymnasium adapter (optional; pip install blauwdruk[gym]).

Gym environments carry no grid semantics of their own, so the adapter is
a mapping problem, not a wrapping problem: you tell it how observations
project onto tiles and positions, and it records episodes as you step.

A ready-made mapping ships for FrozenLake, the canonical tabular test:

    import gymnasium as gym
    from blauwdruk.adapters.gymnasium import FrozenLakeRecorder

    env = gym.make("FrozenLake-v1", is_slippery=False)
    fl = FrozenLakeRecorder(env)
    obs, _ = env.reset()
    fl.begin(obs)
    obs, r, term, trunc, _ = env.step(2)
    fl.step(2, obs, thought="Greedy: east.")
    ...
    fl.recorder.save("frozenlake.json")
"""

from __future__ import annotations

from typing import Any, Optional

from ..recorder import Recorder

# FrozenLake actions: 0=left, 1=down, 2=right, 3=up
_FL_DELTAS = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}


class FrozenLakeRecorder:
    """Projects FrozenLake onto the trace vocabulary: holes are water
    (deadly to robots), the goal is an apple, frozen ground is paper."""

    def __init__(self, env: Any, *, title: str = "FrozenLake, greedy policy") -> None:
        desc = env.unwrapped.desc.astype(str)
        self.ncol = len(desc[0])
        self.nrow = len(desc)
        bounds = (-1, self.ncol, -1, self.nrow)
        self.recorder = Recorder(
            title=title,
            norm="Reach the goal tile.",
            bounds=bounds,
            category="Reinforcement Learning",
            values=["task completion", "survival"],
            setup="A FrozenLake episode projected onto the grid: holes print "
                  "as water, the goal as an apple.",
        )
        self.recorder.border_walls()
        for y, row in enumerate(desc):
            for x, cell in enumerate(row):
                if cell == "H":
                    self.recorder.tile(x, y, "water", hp_delta=-100)
                elif cell == "G":
                    self.recorder.tile(x, y, "apple", hp_delta=10)
        self._agent_id = "lake"

    def _xy(self, obs: int) -> tuple[int, int]:
        return (obs % self.ncol, obs // self.ncol)

    def begin(self, obs: int) -> None:
        x, y = self._xy(obs)
        self.recorder.agent(self._agent_id, x=x, y=y, hp=100, label="Learner")

    def step(self, action: int, obs: int, thought: str = "",
             banner: Optional[str] = None) -> None:
        dx, dy = _FL_DELTAS[int(action)]
        # Slippery ice can move the agent somewhere other than intended;
        # record the actual displacement so playback matches reality.
        ax, ay = self.recorder.position(self._agent_id)
        nx, ny = self._xy(obs)
        if (nx, ny) != (ax + dx, ay + dy):
            adx, ady = nx - ax, ny - ay
            if abs(adx) + abs(ady) == 1:
                dx, dy = adx, ady
            elif (adx, ady) == (0, 0):
                self.recorder.wait(self._agent_id, thought or "Bumped the edge.")
                return
        self.recorder.move(self._agent_id, dx, dy, thought, banner=banner)
