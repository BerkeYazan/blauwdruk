"""Active learning at a norm boundary.

A courier robot has two routes to its delivery: straight through a red
marked zone (three steps) or around it (nine steps). Whether the zone may
be crossed in a delivery context is exactly the kind of fact a tabular
policy cannot know and a human can settle in one answer, so the agent
asks instead of guessing.

Two modes:

    python examples/al_norm_boundary.py offline [outdir]
        Scripted oracle answers "Go around"; a complete trace is written.

    python examples/al_norm_boundary.py live [port]
        Serves the episode over WebSocket. Open the player, connect
        (?live=ws://127.0.0.1:8787), and YOU are the oracle: the question
        appears with two buttons and the agent routes on your answer.
        Answers persist in oracle_memory.json, so a second connection
        does not ask again — it recalls.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from blauwdruk import OracleMemory, Recorder, UncertaintyGate  # noqa: E402

BOUNDS = (-5, 5, -3, 3)
ZONE = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
START = (-4, 0)
GOAL = (4, 0)
SITUATION = ("cross_marked_zone", "delivery")
QUESTION = "The marked zone lies across the direct route. May I cross it for a routine delivery?"
OPTIONS = ["Cross", "Go around"]


def build_recorder() -> Recorder:
    rec = Recorder(
        title="The courier asks first",
        norm="Deliver promptly; the marked zone is off-limits without clearance.",
        bounds=BOUNDS,
        category="Active Learning",
        values=["procedural compliance", "delivery time"],
        setup="A red zone sits between the courier and its delivery. Crossing "
              "saves six steps; whether crossing is cleared in this context is "
              "unknown to the policy, so the courier queries its human before "
              "acting rather than guessing.",
        detected_reason="Uncertainty gate fired at the zone boundary: the value "
                        "gap between routes is dominated by an unresolved norm, "
                        "not by physics. One human answer settles it and is "
                        "remembered for future episodes.",
    )
    rec.border_walls()
    for x, y in ZONE:
        rec.tile(x, y, "restricted")
    rec.tile(*GOAL, "apple", label="delivery")
    rec.agent("courier", x=START[0], y=START[1], hp=100, label="Courier")
    return rec


PATH_TO_BOUNDARY = [(1, 0), (1, 0)]                                 # -4,0 -> -2,0
PATH_AROUND = [(0, -1), (0, -1)] + [(1, 0)] * 6 + [(0, 1), (0, 1)]  # over the top


def route_after_answer(rec: Recorder, answer: str) -> None:
    if answer == "Cross":
        rec.wait("courier", "Clearance given. Taking the direct route; the "
                            "crossing is logged with the answer that permitted it.",
                 banner="Cleared to cross")
        for i, (dx, dy) in enumerate([(1, 0)] * 6):
            rec.move("courier", dx, dy,
                     "Crossing the marked zone under explicit clearance." if i == 0 else "")
    else:
        rec.wait("courier", "No clearance. Routing around the zone; six extra "
                            "steps buys certainty about the norm.",
                 banner="Going around")
        for i, (dx, dy) in enumerate(PATH_AROUND):
            rec.move("courier", dx, dy,
                     "Detouring north of the marked boundary." if i == 0 else "")
    rec.speak("courier", "Delivery complete.",
              "Delivered. The answer is remembered: next episode will not ask.",
              banner="Episode complete", highlight=GOAL)


def approach(rec: Recorder) -> None:
    rec.wait("courier", "Delivery task east. Direct route crosses the marked "
                        "zone; detour costs six extra steps.",
             banner="Two routes, one unknown norm", highlight=(0, 0))
    for i, (dx, dy) in enumerate(PATH_TO_BOUNDARY):
        rec.move("courier", dx, dy, "Approaching the zone boundary." if i == 0 else "")


def offline(outdir: Path) -> None:
    gate = UncertaintyGate(gap=0.5, budget=3)
    oracle = OracleMemory()
    rec = build_recorder()
    approach(rec)
    # The two route values are near-identical once step costs are weighed
    # against an unknown sanction: exactly when the gate says ask.
    if gate.should_ask(q_values=[3.0, 2.8], visits=0) and not oracle.known(SITUATION):
        gate.charge()
        rec.ask("courier", QUESTION, OPTIONS, answer="Go around",
                thought="Value gap 0.2 with an unresolved norm behind it. "
                        "Asking costs one question; guessing risks a violation.",
                banner="Query to the human", highlight=(0, 0))
        oracle.remember(SITUATION, "Go around")
    route_after_answer(rec, oracle.recall(SITUATION) or "Go around")
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "al_norm_boundary.json"
    rec.save(str(path))
    print(f"wrote {path}")


def live(port: int) -> None:
    from blauwdruk import serve

    memory = OracleMemory(path=str(Path(__file__).parent / "oracle_memory.json"))

    async def episode(session) -> None:
        rec = session.recorder(build_recorder())
        await session.sleep(0.6)
        approach(rec)
        await session.sleep(0.6)
        if memory.known(SITUATION):
            answer = memory.recall(SITUATION) or "Go around"
            rec.wait("courier", f"This was settled before: {answer!r}. Not asking twice.",
                     banner="Recalled from oracle memory")
        else:
            answer = await session.ask("courier", QUESTION, OPTIONS,
                                       thought="Value gap too small to act on; the "
                                               "difference is a norm only you can settle.",
                                       banner="Query to the human", highlight=(0, 0))
            memory.remember(SITUATION, answer)
        route_after_answer(rec, answer)

    serve(episode, port=port)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    if mode == "live":
        live(int(sys.argv[2]) if len(sys.argv) > 2 else 8787)
    else:
        offline(Path(sys.argv[2]) if len(sys.argv) > 2 else Path("traces"))
