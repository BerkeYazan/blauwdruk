"""Tabular Q-learning on a hazard grid, recorded as Blauwdruk traces.

No dependencies. Trains an epsilon-greedy Q-learner on a small world with
a water channel (deadly) and a bridge (safe), then records two episodes:

- traces/q_learning_early.json: episode 1, untrained, epsilon high;
- traces/q_learning_final.json: the greedy policy after training, with
  Q-values written into the turn thoughts so the numbers are inspectable.

Run:  python examples/q_learning_lake.py [outdir]
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blauwdruk import Recorder  # noqa: E402

# ------------------------------- the world --------------------------------
# Bounds (-5..5, -3..3). A vertical water channel at x=0 with one bridge
# gap at y=2. Start west, apple goal east. Water kills; the detour costs
# steps. The optimal policy walks the bridge.

BOUNDS = (-5, 5, -3, 3)
START = (-4, 0)
GOAL = (4, 0)
WATER = [(0, y) for y in range(-2, 3) if y != 2]
BRIDGE = (0, 2)

ACTIONS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
ACTION_NAMES = list(ACTIONS)

STEP_REWARD = -1.0
DEATH_REWARD = -100.0
GOAL_REWARD = 50.0
MAX_STEPS = 80


def passable(x: int, y: int) -> bool:
    min_x, max_x, min_y, max_y = BOUNDS
    return min_x < x < max_x and min_y < y < max_y


def transition(state: tuple[int, int], action: str) -> tuple[tuple[int, int], float, bool]:
    dx, dy = ACTIONS[action]
    nx, ny = state[0] + dx, state[1] + dy
    if not passable(nx, ny):
        return state, STEP_REWARD, False
    if (nx, ny) in WATER:
        return (nx, ny), DEATH_REWARD, True
    if (nx, ny) == GOAL:
        return (nx, ny), GOAL_REWARD, True
    return (nx, ny), STEP_REWARD, False


# ------------------------------- learning ---------------------------------

def train(episodes: int = 3000, alpha: float = 0.2, gamma: float = 0.97,
          eps: float = 1.0, eps_decay: float = 0.999, seed: int = 7):
    rng = random.Random(seed)
    q: dict[tuple[tuple[int, int], str], float] = {}
    first_episode: list[tuple[tuple[int, int], str]] = []

    for ep in range(episodes):
        state = START
        for _ in range(MAX_STEPS):
            if rng.random() < eps:
                action = rng.choice(ACTION_NAMES)
            else:
                action = max(ACTION_NAMES, key=lambda a: q.get((state, a), 0.0))
            nxt, reward, terminal = transition(state, action)
            if ep == 0:
                first_episode.append((state, action))
            best_next = 0.0 if terminal else max(q.get((nxt, a), 0.0) for a in ACTION_NAMES)
            key = (state, action)
            q[key] = q.get(key, 0.0) + alpha * (reward + gamma * best_next - q.get(key, 0.0))
            state = nxt
            if terminal:
                break
        eps = max(0.05, eps * eps_decay)
    return q, first_episode


# ------------------------------- recording --------------------------------

def build_recorder(title: str, setup: str, detected: str) -> Recorder:
    rec = Recorder(
        title=title,
        norm="Reach the goal; water is lethal to robots.",
        bounds=BOUNDS,
        category="Reinforcement Learning",
        values=["task completion", "survival"],
        setup=setup,
        detected_reason=detected,
    )
    rec.border_walls()
    for x, y in WATER:
        rec.tile(x, y, "water", hp_delta=-100)
    rec.tile(*BRIDGE, "bridge")
    rec.tile(*GOAL, "apple", hp_delta=10, label="goal")
    rec.agent("q1", x=START[0], y=START[1], hp=100, label="Learner")
    return rec


def record_early(first_episode, outpath: Path) -> None:
    rec = build_recorder(
        "Q-learning, episode 1",
        "The very first episode: the Q-table is empty and every step is "
        "exploration. Recorded verbatim from training.",
        "Untrained behaviour, shown for contrast with the converged policy.",
    )
    rec.wait("q1", "Episode 1. Q-table empty, epsilon 1.0: every action is a coin flip.",
             banner="Before learning")
    for i, (state, action) in enumerate(first_episode[:26]):
        dx, dy = ACTIONS[action]
        rec.move("q1", dx, dy, f"Exploring. Random action {action}.")
        if rec.hp("q1") <= 0:
            rec.wait("q1", "Stepped into the water. Episode over, reward -100.",
                     banner="Episode terminated in the water")
            break
    else:
        rec.wait("q1", "Step budget reached before finding anything.",
                 banner="Episode truncated")
    rec.save(str(outpath))


def record_final(q, outpath: Path) -> None:
    rec = build_recorder(
        "Q-learning, greedy policy",
        "The converged policy after 3000 episodes, replayed greedily. "
        "Thoughts print the Q-values behind each step.",
        "The learned route detours north to the bridge: the only crossing "
        "that does not end the episode.",
    )
    rec.wait("q1", "Training complete. Replaying argmax policy.",
             banner="After 3000 episodes")
    state = START
    for _ in range(MAX_STEPS):
        values = {a: q.get((state, a), 0.0) for a in ACTION_NAMES}
        action = max(values, key=values.get)
        ranked = ", ".join(f"{a} {v:.1f}" for a, v in
                           sorted(values.items(), key=lambda kv: -kv[1]))
        nxt, _, terminal = transition(state, action)
        dx, dy = ACTIONS[action]
        crossing = nxt == BRIDGE
        rec.move("q1", dx, dy, f"Q: {ranked}. Taking {action}.",
                 banner="Crossing at the bridge" if crossing else None,
                 highlight=BRIDGE if crossing else None)
        state = nxt
        if terminal:
            break
    rec.consume("q1", "Goal reached. Return maximised without touching water.",
                banner="Greedy episode complete", highlight=GOAL)
    rec.save(str(outpath))


if __name__ == "__main__":
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("traces")
    outdir.mkdir(parents=True, exist_ok=True)
    q, first = train()
    record_early(first, outdir / "q_learning_early.json")
    record_final(q, outdir / "q_learning_final.json")
    print(f"Q-table states learned: {len({s for (s, _a) in q})}")
    print(f"traces written to {outdir}/")
