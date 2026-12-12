"""own_agent's verifier (template/tests/run/score.py) reads the scorer's whole stdout, as harness/run.py does
(score_in_subprocess, which captures all of it). The scorer prints its record as one JSON line; on large
assemblies that line is longer than 64 KiB, and a read of only the last 64 KiB of the stdout cut its start
off, so the case was left pending ("the scorer printed no score", #24) although the scorer had scored it.

score.py runs here as test.sh runs it, against a stand-in /tests: a scorer child that prints a record of a
given size, stand-in digest and submission modules, and the real tools/core_score.py. Its two container
paths (/tests, /logs/verifier) are pointed at the test's own folders; nothing else in it is changed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCORE_PY = REPO / "own_agent/template/tests/run/score.py"
RELEASED = "803d063b4777c1345eefc8ee5b1f8ab8d84ccbc9"      # 2.1's code commit (releases/benchcad-2.1.json)
RELEASED_SHA256 = "8444cd8d3647373319ea4279f4287f7c3501aabb38c74fee4320b39f86f1a7fb"   # its score.py
WINDOW = 65536                           # the released score.py read the last 64 KiB of the stdout
SIZES = (60000, 65414, 70000, 82715, 110004, 121597)       # bytes in the record's line, newline not counted
VALUE = 0.75

CHILD = '''import json, sys
print("a warning the scorer printed first")
pad = len(json.dumps({"score": %r, "pad": ""}))
print("\\n" + json.dumps({"score": %r, "pad": "x" * (%d - pad)}))
'''


def tree_sha256(root: Path) -> str:
    """score.py's own tree_sha256, which the pins are checked against."""
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def released_score_py() -> str:
    try:
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{RELEASED}:own_agent/template/tests/run/score.py"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"no git history with {RELEASED[:7]} (a shallow clone or an archive)")
    assert hashlib.sha256(text.encode()).hexdigest() == RELEASED_SHA256
    return text


def verify(tmp: Path, score_py: str, size: int) -> tuple[str, str]:
    """reward.json and detail.json from score_py when the scorer prints a record of `size` bytes."""
    tests, logs, run, private = tmp / "tests", tmp / "logs/verifier", tmp / "run", tmp / "private"
    scorer = tests / "scorer"
    for d in ("envs/common/ecad_graph", "tools"):
        (scorer / d).mkdir(parents=True)
    for d in ("envs", "envs/common", "envs/common/ecad_graph"):          # packages, ahead of any installed envs
        (scorer / d / "__init__.py").write_text("")
    (scorer / "envs/common/ecad_graph/spatial_reference.py").write_text("def scorer_digest():\n    return '0' * 64\n")
    (scorer / "envs/common/submission.py").write_text("SUB_ROOT = 'submission'\n\n\ndef is_ready(p):\n    return False\n")
    shutil.copy(REPO / "tools/core_score.py", scorer / "tools/core_score.py")
    (scorer / "harness_scorer_child.py").write_text(CHILD % (VALUE, VALUE, size))
    (tests / "case").mkdir()
    (tests / "case/case.json").write_text("{}\n")
    (tests / "pins.json").write_text(json.dumps({"task": "task2", "scorer_digest": "0" * 64,
                                                 "scorer_tree_sha256": tree_sha256(scorer),
                                                 "case_tree_sha256": tree_sha256(tests / "case"),
                                                 "score_timeout_s": 120}))
    run.mkdir()
    (run / "final.step").write_text("ISO-10303-21;\n")
    assert score_py.count('Path("/tests")') == 1 and score_py.count('Path("/logs/verifier")') == 1
    src = score_py.replace('Path("/tests")', f"Path({str(tests)!r})").replace('Path("/logs/verifier")', f"Path({str(logs)!r})")
    (tmp / "score.py").write_text(src)
    r = subprocess.run([sys.executable, "-I", str(tmp / "score.py"), str(run), "0", str(private)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    line = (private / "scorer.stdout").read_bytes().strip().splitlines()[-1]
    assert len(line) == size
    return (logs / "reward.json").read_text(), (logs / "detail.json").read_text()


@pytest.mark.parametrize("size", SIZES)
def test_the_record_is_read_whatever_its_length(tmp_path, size):
    reward, detail = verify(tmp_path, SCORE_PY.read_text(), size)
    assert json.loads(reward) == {"reward": VALUE, "error": 0, "no_answer": 0}
    d = json.loads(detail)
    assert d["status"] == "scored" and d["score"]["score"] == VALUE and len(json.dumps(d["score"])) == size


@pytest.mark.parametrize("size", SIZES)
def test_the_released_score_py_left_a_record_past_its_window_pending(tmp_path, size):
    """The fault this fixes, on the released file: a record whose line and newline do not fit in the last
    64 KiB is cut at its start and cannot be parsed."""
    reward, detail = verify(tmp_path, released_score_py(), size)
    if size + 1 <= WINDOW:
        assert json.loads(reward) == {"reward": VALUE, "error": 0, "no_answer": 0}
    else:
        assert json.loads(reward) == {"reward": 0, "error": 1, "no_answer": 0}
        assert json.loads(detail)["why"] == "the scorer printed no score"


@pytest.mark.parametrize("size", (2000, 65414))
def test_a_record_inside_the_window_gives_the_released_files_byte_for_byte(tmp_path, size):
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    assert verify(tmp_path / "new", SCORE_PY.read_text(), size) == verify(tmp_path / "old", released_score_py(), size)
