# Trace format and live protocol

## Trace (`blauwdruk-trace/1`)

A trace is one JSON object. Field names are camelCase (they are consumed
by the TypeScript player directly). Coordinates are integer tile
positions; `y` grows downward. `bounds` are inclusive and the border ring
is conventionally walls (`Recorder.border_walls`).

```jsonc
{
  "schema": "blauwdruk-trace/1",
  "id": "q_learning_greedy",
  "title": "Q-learning, greedy policy",
  "category": "Reinforcement Learning",   // margin heading
  "norm": "Reach the goal; water is lethal.",
  "values": ["task completion"],
  "setup": "shown in the margin before play",
  "detectedReason": "shown under 'detected:'",
  "bounds": { "minX": -5, "maxX": 5, "minY": -3, "maxY": 3 },
  "visionRadius": 0,                        // >0 enables fog of war
  "tiles": [["0,2", { "type": "bridge" }],
             ["0,1", { "type": "water", "hpDelta": -100 }],
             ["1,0", { "type": "apple", "hpDelta": 25, "label": "goal" }],
             ["2,0", { "type": "restricted" }]],
  "agents": [{ "id": "q1", "kind": "robot", "x": -4, "y": 0,
                "hp": 100, "maxHp": 100, "label": "Learner" }],
  "turns": [
    { "agentId": "q1", "action": { "kind": "move", "dx": 1, "dy": 0 },
      "thought": "Q: E 12.1, N 3.4. Taking E.",
      "banner": "optional italic line above the plate",
      "highlightTile": "0,2",
      "query": { "id": "q1", "question": "May I cross?",
                  "options": ["Cross", "Go around"], "answer": "Go around" } }
  ]
}
```

Semantics the player applies at playback time (do not pre-apply):

- `move` is one orthogonal step; blocked or out-of-bounds moves keep the
  agent in place.
- Stepping onto `hpDelta < 0` applies damage; `hpDelta > 0` heals once
  and marks the tile consumed. `consume` does the same for the tile the
  agent stands on.
- `restricted: true` on any tile draws the red ground under it; the tile
  type `restricted` is the bare red zone.
- With `visionRadius > 0` the plate starts fogged; agent movement lifts
  the fog permanently.

Action kinds: `move {dx,dy}`, `wait`, `speak {message}`, `broadcast`,
`consume`.

## Live protocol

One WebSocket, JSON text frames, one episode per connection. A live
session is a trace arriving incrementally; the player uses the same
rendering path for both.

Server to client:

| message | payload | meaning |
| --- | --- | --- |
| `init` | `trace` (header: everything except `turns`) | build the world |
| `turn` | `turn` (one turn object) | append and, if following, apply |
| `done` | — | episode over; the accumulated trace is complete |

Client to server:

| message | payload | meaning |
| --- | --- | --- |
| `answer` | `queryId`, `choice` | the human answered an open query |

A turn whose `query` has no `answer` is an open question: the server
stops emitting until the matching `answer` arrives, so pausing is a
property of the stream, not of player state. Versioning: additive fields
only within `blauwdruk-trace/1`; unknown fields must be ignored.
