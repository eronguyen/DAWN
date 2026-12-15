"""The guards that run before a stage starts: the proprio width of an export's expert
(Dawn.load_export) and stage 3's check of INIT's expert (scripts/train_stage3.sh)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from torch import nn

from dawn.models.arch.dawn import check_proprio_width

ROOT = Path(__file__).resolve().parents[1]


class Expert(nn.Module):
    def __init__(self, proprio_dim):
        super().__init__()
        self.proprio_in = nn.Sequential(nn.Linear(proprio_dim, 4), nn.Mish(), nn.Linear(4, 4))


def test_proprio_width_matches_or_says_how():
    check_proprio_width(Expert(15).state_dict(), Expert(15))             # same width: loads
    check_proprio_width({}, Expert(15))                                  # no proprio_in: no check
    with pytest.raises(ValueError, match=r"reads 8 proprio columns.*15.*data\.proprio=null"):
        check_proprio_width(Expert(8).state_dict(), Expert(15))
    with pytest.raises(ValueError, match=r"reads 15 proprio columns.*8.*proprio_indices"):
        check_proprio_width(Expert(15).state_dict(), Expert(8))


def fake_export(directory, target):
    directory.mkdir(parents=True)
    (directory / "model.pth").write_bytes(b"")
    (directory / "config.json").write_text(json.dumps({"expert": {"_target_": target}}))
    return directory


def stage3(init, expert):
    env = dict(os.environ, INIT=str(init), EXPERT=expert, PY=sys.executable)
    return subprocess.run(["bash", str(ROOT / "scripts/train_stage3.sh")], env=env,
                          capture_output=True, text=True, timeout=60)


def test_stage3_refuses_another_expert(tmp_path):
    edp = fake_export(tmp_path / "edp", "dawn.models.action_expert.edp.EnhancedDiffusionPolicy")
    run = stage3(edp, "smile")
    assert run.returncode == 1 and "has a EnhancedDiffusionPolicy expert, EXPERT=smile" in run.stderr
    run = stage3(edp, "dit")
    assert run.returncode == 1 and "EXPERT must be edp or smile" in run.stderr
    run = stage3(tmp_path / "missing", "edp")
    assert run.returncode == 1 and "no export at" in run.stderr


def test_init_takes_only_what_init_director_and_init_expert_do_not(monkeypatch):
    """`init` gives the director and the expert, unless `init_director` / `init_expert`
    supplies one: then `init` is not read for it (a stage-1 export's expert does not fit a
    stage-3 one, so stage 3 = init=<stage 1> init_expert=<stage 2> must not load it)."""
    from dawn.models.arch import dawn as arch

    monkeypatch.setattr(arch.torch, "load", lambda path, **kw: str(path))
    loads = []

    class Stub:
        def load_export(self, state, parts):
            loads.append((Path(state).parent.name, parts))

    def run(**cfg):
        loads.clear()
        arch.Dawn.initialize(Stub(), cfg)
        return list(loads)

    assert run(init="s1") == [("s1", ("director", "expert"))]
    assert run(init="s1", init_expert="s2") == [("s1", ("director",)), ("s2", ("expert",))]
    assert run(init="s1", init_director="d") == [("s1", ("expert",)), ("d", ("director",))]
    assert run(init="s1", init_director="d", init_expert="s2") == [("d", ("director",)),
                                                                    ("s2", ("expert",))]
    assert run() == []
