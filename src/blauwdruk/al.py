"""Active-learning primitives for tabular agents.

The full design discussion lives in docs/ACTIVE_LEARNING.md. This module
keeps the pieces that are useful today, for tabular Q-learners and small
MAS settings:

- ``UncertaintyGate``: decide *when* a question is worth a human's time.
- ``OracleMemory``: never ask the same thing twice; answers persist.
- ``qbc_disagreement``: query-by-committee over an ensemble of Q-tables.

The asking itself goes through ``Session.ask`` (live) or ``Recorder.ask``
(offline, scripted oracle) — this module only supplies the judgement of
whether asking is warranted.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, Hashable, List, Mapping, Optional, Sequence


class UncertaintyGate:
    """Ask only when the learner is genuinely unsure.

    Two signals, both cheap and both meaningful for tabular learners:
    - value gap: the best and second-best action values are close, so the
      policy is near-arbitrary at this state;
    - novelty: the state has been visited fewer than ``min_visits`` times,
      so the values themselves are noise.

    A question passes the gate when either signal fires and the budget is
    not exhausted. Every accepted question spends one unit of budget:
    human attention is the scarcest resource in the loop.
    """

    def __init__(self, *, gap: float = 0.1, min_visits: int = 3, budget: int = 10) -> None:
        self.gap = gap
        self.min_visits = min_visits
        self.budget = budget
        self.spent = 0

    def should_ask(self, q_values: Sequence[float], visits: int) -> bool:
        if self.spent >= self.budget:
            return False
        if visits < self.min_visits:
            return True
        ordered = sorted(q_values, reverse=True)
        return len(ordered) >= 2 and (ordered[0] - ordered[1]) < self.gap

    def charge(self) -> None:
        self.spent += 1


class OracleMemory:
    """Answers already paid for. Keyed by anything hashable you consider
    'the same situation' — a state, a (state, action) pair, a norm id.

    Optionally persists to a JSON file so answers survive across runs:
    an answer given once in a live session keeps steering training later.
    """

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = path
        self._answers: Dict[str, str] = {}
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self._answers = json.load(f)

    @staticmethod
    def _key(situation: Hashable) -> str:
        return repr(situation)

    def known(self, situation: Hashable) -> bool:
        return self._key(situation) in self._answers

    def recall(self, situation: Hashable) -> Optional[str]:
        return self._answers.get(self._key(situation))

    def remember(self, situation: Hashable, answer: str) -> None:
        self._answers[self._key(situation)] = answer
        if self._path:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._answers, f, indent=2, ensure_ascii=False)


def qbc_disagreement(committee_q_values: Sequence[Mapping[Hashable, float]],
                     actions: Sequence[Hashable]) -> float:
    """Query-by-committee: vote entropy over the argmax actions of an
    ensemble (e.g. Q-tables trained with different seeds). 0 means the
    committee agrees; log(len(actions)) is maximal disagreement — the
    classic signal that a label would be informative."""
    votes: Dict[Hashable, int] = {}
    for q in committee_q_values:
        best = max(actions, key=lambda a: q.get(a, 0.0))
        votes[best] = votes.get(best, 0) + 1
    n = len(committee_q_values)
    entropy = 0.0
    for count in votes.values():
        p = count / n
        entropy -= p * math.log(p)
    return entropy
