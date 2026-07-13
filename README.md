# blauwdruk

Record reinforcement-learning and multi-agent episodes as replayable,
annotated grid-world traces, and stream them live to a browser player
with human-in-the-loop queries.

The renderer is the Blauwdruk grid-world player (the scenario player at
[berkeyazan.com/research/grid-world](https://berkeyazan.com/research/grid-world)):
a printed world in warm grey ink, an ultramarine agent, carmine for
normative constraints, fog of war, per-turn thoughts, banners, and HP.
This package is the write side: anything that can call Python can produce
an episode the player renders.

## Install

```bash
pip install -e .            # recorder only, no dependencies
pip install -e ".[serve]"   # + live WebSocket sessions
```

## Record an episode

```python
from blauwdruk import Recorder

rec = Recorder(title="Q-learning crosses the lake",
               norm="Reach the goal; water is lethal to robots.",
               bounds=(-5, 5, -3, 3))
rec.border_walls()
rec.tile(0, 1, "water", hp_delta=-100)
rec.tile(0, 2, "bridge")
rec.tile(4, 0, "apple", hp_delta=10, label="goal")
rec.agent("q1", x=-4, y=0, label="Learner")

rec.move("q1", 1, 0, thought="Q: E 12.1, N 3.4. Taking E.")
rec.save("episode.json")
```

Load `episode.json` in the player (drag it onto the page, use the Trace
button, or `?trace=<url>`). Effects are computed at playback: hazardous
tiles hurt, one-shot food heals, fog lifts with vision.

## Stream a live episode (and ask the human)

```python
from blauwdruk import Recorder, serve

async def episode(session):
    rec = session.recorder(Recorder(...))
    rec.move("courier", 1, 0, thought="Approaching the marked zone.")
    choice = await session.ask("courier",
        "May I cross the marked zone for a routine delivery?",
        ["Cross", "Go around"])
    # ...route on the answer; it is recorded into the trace
serve(episode)  # ws://127.0.0.1:8787
```

Open the player with `?live=ws://127.0.0.1:8787`: turns stream in, and
`ask` renders as buttons in the margin. Your coroutine resumes with the
click. `OracleMemory` persists answers so nothing is asked twice;
`UncertaintyGate` decides when a question is worth a human's attention.
See `docs/ACTIVE_LEARNING.md` for the full design space.

## Examples

- `examples/q_learning_lake.py` — dependency-free tabular Q-learning;
  records the untrained first episode and the converged greedy policy
  (Q-values printed into the thoughts).
- `examples/al_norm_boundary.py` — active learning at a norm boundary;
  `offline` writes a scripted trace, `live` makes you the oracle.

## Layout

- `src/blauwdruk/trace.py` — the versioned trace format (`blauwdruk-trace/1`)
- `src/blauwdruk/recorder.py` — the write-side API
- `src/blauwdruk/serve.py` — live sessions over WebSocket
- `src/blauwdruk/al.py` — active-learning primitives
- `docs/PROTOCOL.md` — trace format and wire protocol
- `docs/ACTIVE_LEARNING.md` — query taxonomy, strategies, roadmap
