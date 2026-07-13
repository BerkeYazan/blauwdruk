"""Live sessions: stream an episode to the player as it happens.

The protocol is deliberately dull — a live session is just a trace
arriving slowly:

    server -> client   {"type": "init", "trace": {...header, no turns}}
    server -> client   {"type": "turn", "turn": {...}}          (repeated)
    server -> client   {"type": "done"}
    client -> server   {"type": "answer", "queryId": "...", "choice": "..."}

The player connects (ws://127.0.0.1:8787 by default, or whatever you pass
to ``?live=`` on the page), receives the world, and renders turns as they
stream in. When your code awaits ``session.ask(...)`` the player shows the
options as buttons and your coroutine resumes with the human's choice —
that is the whole active-learning loop.

Usage:

    from blauwdruk import Recorder, serve

    async def episode(session):
        rec = session.recorder(Recorder(...))   # attach + init sent
        rec.move("r1", 1, 0, thought="...")
        choice = await session.ask("r1", "Cross the marked zone?",
                                   ["Cross", "Go around"])
        ...

    serve(episode)          # blocks; one episode per connection

Requires the ``websockets`` package (``pip install blauwdruk[serve]``).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Awaitable, Callable, Dict, Optional, Sequence, Union

from .recorder import Recorder, XY
from .trace import Turn


class Session:
    """One connected viewer running one episode."""

    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._rec: Optional[Recorder] = None
        self._outbox: "asyncio.Queue[Optional[dict]]" = asyncio.Queue()
        self._answers: Dict[str, "asyncio.Future[str]"] = {}

    def recorder(self, rec: Recorder) -> Recorder:
        """Attach a recorder: sends the world header now, then mirrors every
        recorded turn to the viewer as it is recorded."""
        self._rec = rec
        rec.on_turn = lambda turn: self._outbox.put_nowait(
            {"type": "turn", "turn": turn.to_json()}
        )
        self._outbox.put_nowait({"type": "init", "trace": rec.trace().header_json()})
        return rec

    async def ask(self, agent_id: str, question: str, options: Sequence[str],
                  thought: str = "", *, banner: Optional[str] = None,
                  highlight: Optional[Union[str, XY]] = None) -> str:
        """Put a question to the human at the other end and wait for the
        click. The recorded turn gets the answer written into it, so the
        saved trace doubles as the audit log of the exchange."""
        if self._rec is None:
            raise RuntimeError("attach a recorder before asking")
        turn = self._rec.ask(agent_id, question, options, None, thought,
                             banner=banner, highlight=highlight)
        assert turn.query is not None
        fut: "asyncio.Future[str]" = asyncio.get_running_loop().create_future()
        self._answers[turn.query.id] = fut
        choice = await fut
        turn.query.answer = choice
        return choice

    async def sleep(self, seconds: float) -> None:
        """Pace the stream (a courtesy to the viewer, not a requirement)."""
        await asyncio.sleep(seconds)

    def done(self) -> None:
        self._outbox.put_nowait({"type": "done"})
        self._outbox.put_nowait(None)  # sender sentinel

    # ------------------------------ plumbing ------------------------------

    async def _sender(self) -> None:
        while True:
            msg = await self._outbox.get()
            if msg is None:
                return
            await self._ws.send(json.dumps(msg))

    async def _receiver(self) -> None:
        async for raw in self._ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "answer":
                fut = self._answers.pop(msg.get("queryId", ""), None)
                if fut is not None and not fut.done():
                    fut.set_result(str(msg.get("choice", "")))


EpisodeFn = Callable[[Session], Awaitable[None]]


def serve(episode: EpisodeFn, host: str = "127.0.0.1", port: int = 8787) -> None:
    """Serve one live episode per connection until interrupted."""
    try:
        from websockets.asyncio.server import serve as ws_serve  # websockets >= 13
    except ImportError:  # pragma: no cover - older websockets
        from websockets.server import serve as ws_serve  # type: ignore

    async def handler(ws: Any) -> None:
        session = Session(ws)
        receiver = asyncio.ensure_future(session._receiver())
        try:
            run = asyncio.ensure_future(_run_episode(episode, session))
            await session._sender()
            await run
        finally:
            receiver.cancel()

    async def _run_episode(fn: EpisodeFn, session: Session) -> None:
        try:
            await fn(session)
        finally:
            session.done()

    async def main() -> None:
        async with ws_serve(handler, host, port):
            print(f"blauwdruk live on ws://{host}:{port} — open the player and connect")
            await asyncio.Future()  # run forever

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
