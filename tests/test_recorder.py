import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from blauwdruk import OracleMemory, Recorder, UncertaintyGate, qbc_disagreement


def make_rec() -> Recorder:
    rec = Recorder(title="t", norm="n", bounds=(-3, 3, -2, 2))
    rec.border_walls()
    rec.tile(1, 0, "water", hp_delta=-40)
    rec.tile(2, 0, "apple", hp_delta=25)
    rec.agent("a", x=-2, y=0, hp=50)
    return rec


def test_move_applies_damage_and_healing():
    rec = make_rec()
    rec.move("a", 1, 0)
    rec.move("a", 1, 0)
    rec.move("a", 1, 0)  # water at (1,0)
    assert rec.hp("a") == 10
    rec.move("a", 1, 0)  # apple at (2,0), one-shot heal
    assert rec.hp("a") == 35
    assert rec.tile_at(2, 0).consumed is True
    rec.move("a", -1, 0)  # back onto water: hurts again (not one-shot)
    assert rec.hp("a") == 0


def test_blocked_and_out_of_bounds_moves_stay_put():
    rec = make_rec()
    rec.move("a", -1, 0)  # (-3,0) is the border wall: blocked
    assert rec.position("a") == (-2, 0)
    rec.move("a", 0, -1)
    rec.move("a", 0, -1)  # (-2,-2)... border at y=-2 interior? bounds -2..2 interior -1..1
    assert rec.position("a") == (-2, -1)


def test_diagonal_moves_rejected():
    rec = make_rec()
    with pytest.raises(ValueError):
        rec.move("a", 1, 1)


def test_query_roundtrips_into_json():
    rec = make_rec()
    rec.ask("a", "cross?", ["Yes", "No"], answer="No")
    data = rec.trace().to_json()
    q = data["turns"][-1]["query"]
    assert q["question"] == "cross?"
    assert q["answer"] == "No"
    assert data["schema"] == "blauwdruk-trace/1"


def test_validation_catches_bad_tiles():
    rec = Recorder(title="t", norm="n", bounds=(-2, 2, -2, 2))
    rec.tile(9, 9, "water")
    problems = rec.trace().validate()
    assert any("outside bounds" in p for p in problems)


def test_save_and_reload(tmp_path):
    rec = make_rec()
    rec.move("a", 0, 1, thought="south")
    path = tmp_path / "t.json"
    rec.save(str(path))
    data = json.loads(path.read_text())
    assert data["turns"][0]["thought"] == "south"
    assert data["agents"][0]["hp"] == 50  # header records the START state


def test_header_is_initial_state_not_final(tmp_path):
    """The serialised world must be the starting state: playback re-applies
    every effect, so a header carrying end-state doubles them."""
    rec = make_rec()
    for _ in range(4):  # walk into water then apple: hp and consumed change
        rec.move("a", 1, 0)
    assert rec.hp("a") == 35
    path = tmp_path / "t.json"
    rec.save(str(path))
    data = json.loads(path.read_text())
    agent = data["agents"][0]
    assert (agent["x"], agent["y"]) == (-2, 0)   # start pose, not final
    assert agent["hp"] == 50                     # start hp, not damaged
    apple = dict(data["tiles"])["2,0"]
    assert "consumed" not in apple or apple["consumed"] is False


def test_uncertainty_gate():
    gate = UncertaintyGate(gap=0.1, min_visits=2, budget=2)
    assert gate.should_ask([1.0, 0.95], visits=10)   # close values
    assert gate.should_ask([5.0, 1.0], visits=1)     # novel state
    assert not gate.should_ask([5.0, 1.0], visits=10)  # confident
    gate.charge()
    gate.charge()
    assert not gate.should_ask([1.0, 0.99], visits=0)  # budget spent


def test_oracle_memory_persists(tmp_path):
    path = tmp_path / "mem.json"
    m1 = OracleMemory(str(path))
    m1.remember(("zone", "delivery"), "Go around")
    m2 = OracleMemory(str(path))
    assert m2.recall(("zone", "delivery")) == "Go around"


def test_qbc_disagreement():
    agree = [{"E": 1.0, "W": 0.0}, {"E": 2.0, "W": 0.1}]
    split = [{"E": 1.0, "W": 0.0}, {"W": 1.0, "E": 0.0}]
    assert qbc_disagreement(agree, ["E", "W"]) == 0.0
    assert qbc_disagreement(split, ["E", "W"]) > 0.5
