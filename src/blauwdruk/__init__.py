"""blauwdruk: record RL and MAS episodes as replayable, annotated traces.

The write side of the Blauwdruk grid-world player: a Recorder for offline
traces, a live WebSocket bridge for streaming episodes (with human-in-the-
loop queries), and small active-learning primitives for tabular agents.
"""

from .trace import Agent, Query, Tile, Trace, Turn, SCHEMA
from .recorder import Recorder
from .al import OracleMemory, UncertaintyGate, qbc_disagreement

try:  # serve needs the optional websockets dependency
    from .serve import Session, serve
except ImportError:  # pragma: no cover
    Session = None  # type: ignore

    def serve(*_args, **_kwargs):  # type: ignore
        raise ImportError("live sessions need the websockets package: "
                          "pip install blauwdruk[serve]")

__version__ = "0.1.0"
__all__ = [
    "Agent", "OracleMemory", "Query", "Recorder", "SCHEMA", "Session",
    "Tile", "Trace", "Turn", "UncertaintyGate", "qbc_disagreement", "serve",
]
