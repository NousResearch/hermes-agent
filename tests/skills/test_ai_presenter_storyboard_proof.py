"""Recap storyboard proof: source changes mark scenes stale, missing photos are
labelled placeholders, and a rejected proof keeps paid generation blocked."""
import json
import runpy
import subprocess
import sys
from pathlib import Path

SCRIPTS = (Path(__file__).resolve().parents[2]
           / "optional-skills/creative/ai-presenter-video/scripts")


def _run(*args, cwd=None):
    return subprocess.run([sys.executable, str(SCRIPTS / "storyboard_proof.py"), *args],
                          capture_output=True, text=True, encoding="utf-8",
                          stdin=subprocess.DEVNULL, cwd=cwd, check=False)


def _trip(tmp_path: Path) -> Path:
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "beach.jpg").write_bytes(b"\xff\xd8fake")
    (tmp_path / "source.md").write_text(
        "# Barcelona trip\n- [arrive] Landed at BCN on 3 May\n"
        "- [hotel] Hotel Arts Barcelona, nights 2-4\n- [beach] Barceloneta beach day\n",
        encoding="utf-8")
    scenes = [
        {"id": "s1", "facts": ["arrive"], "duration_s": 4, "caption": "3 May: BCN",
         "narration": "We landed in Barcelona on the third of May.",
         "visual": {"path": "media/beach.jpg", "rights_confirmed": True, "depicts": "beach"}},
        {"id": "s2", "facts": ["hotel"], "duration_s": 5, "caption": "Hotel Arts",
         "narration": "Three nights at Hotel Arts by the sea.",
         "visual": {"path": "media/hotel.jpg", "rights_confirmed": True,
                    "depicts": "Hotel Arts Barcelona"}},
        {"id": "s3", "facts": ["beach"], "duration_s": 4, "caption": "Barceloneta",
         "narration": "A lazy day on Barceloneta beach.",
         "visual": {"path": "media/beach.jpg", "rights_confirmed": True, "depicts": "beach"}},
    ]
    board = tmp_path / "storyboard.json"
    board.write_text(json.dumps({"source": "source.md", "scenes": scenes}), encoding="utf-8")
    return board


def test_approval_is_bound_to_scene_content_order_and_media(tmp_path):
    board = _trip(tmp_path)
    assert _run("check", str(board)).returncode == 0
    assert _run("approve", str(board)).returncode == 0
    original = board.read_text(encoding="utf-8")
    for edit in (lambda scenes: scenes.reverse(), lambda scenes: scenes.pop(),
                 lambda scenes: scenes[0].update(caption="Edited")):
        data = json.loads(original)
        edit(data["scenes"])
        board.write_text(json.dumps(data), encoding="utf-8")
        assert _run("gate", str(board)).returncode == 3
    board.write_text(original, encoding="utf-8")
    (tmp_path / "media/beach.jpg").write_bytes(b"different")
    assert _run("gate", str(board)).returncode == 3


def test_hotel_change_stales_only_dependent_scene_and_missing_photo_is_placeholder(tmp_path):
    board = _trip(tmp_path)
    assert _run("check", str(board)).returncode == 0
    assert _run("approve", str(board)).returncode == 0
    report = json.loads((tmp_path / "qa/reports/storyboard_proof.json").read_text(encoding="utf-8-sig"))
    s2 = report["scenes"][1]["visual"]
    assert s2["placeholder"] and "not a real image of Hotel Arts Barcelona" in s2["label"]
    assert "PLACEHOLDER" in (tmp_path / "qa/reports/storyboard_proof.md").read_text(encoding="utf-8-sig")
    assert _run("gate", str(board)).returncode == 0

    src = tmp_path / "source.md"
    changed = src.read_text(encoding="utf-8-sig").replace("Hotel Arts Barcelona", "Hotel Casa Fuster")
    src.write_text(changed, encoding="utf-8")
    gate = _run("gate", str(board))
    assert gate.returncode == 3 and "s2: stale" in gate.stderr
    report = json.loads((tmp_path / "qa/reports/storyboard_proof.json").read_text(encoding="utf-8-sig"))
    assert report["stale_scenes"] == ["s2"] and report["review_status"] == "stale"
    _run("static", str(board))
    page = (tmp_path / "outputs/recap_static.html").read_text(encoding="utf-8-sig")
    assert "PLACEHOLDER" in page and "hotel.jpg" not in page


def test_rejected_or_generic_proof_blocks_preflight_remote_generation(tmp_path, monkeypatch):
    board = _trip(tmp_path)
    data = json.loads(board.read_text(encoding="utf-8-sig"))
    data["scenes"].append({"id": "s4", "facts": [], "duration_s": 2, "caption": "Fun!",
                           "narration": "What an unforgettable amazing wonderful trip it was."})
    board.write_text(json.dumps(data), encoding="utf-8")
    refused = _run("approve", str(board))
    assert refused.returncode == 1 and "generic scene" in refused.stderr
    assert "narration needs" in refused.stderr

    assert _run("reject", str(board), "--note", "too generic").returncode == 0
    # Exercise the same preflight decision without requiring a media decoder.
    monkeypatch.syspath_prepend(str(SCRIPTS))
    check = runpy.run_path(str(SCRIPTS / "preflight.py"))["check_storyboard"]
    blockers = []
    check({"artifacts": {"storyboard": "storyboard.json"}}, tmp_path, {}, blockers)
    assert any("storyboard proof is rejected" in b for b in blockers)


def test_approve_requires_the_checked_inputs(tmp_path):
    board = _trip(tmp_path)
    assert _run("approve", str(board)).returncode == 1
    for path in (board, tmp_path / "source.md", tmp_path / "media/beach.jpg"):
        assert _run("check", str(board)).returncode == 0
        path.write_bytes(path.read_bytes().replace(b"Barcelona", b"Madrid") if path != board.parent / "media/beach.jpg"
                         else b"new image")
        assert _run("approve", str(board)).returncode == 1
    assert _run("check", str(board)).returncode == 0
    assert _run("approve", str(board)).returncode == 0


def test_timing_must_be_positive_and_finite(tmp_path):
    board = _trip(tmp_path)
    original = board.read_text(encoding="utf-8")
    for key in ("duration_s", "words_per_second"):
        for value in (-1, 0, "NaN", "Infinity"):
            data = json.loads(original)
            target = data if key == "words_per_second" else data["scenes"][0]
            target[key] = value
            board.write_text(json.dumps(data), encoding="utf-8")
            result = _run("check", str(board))
            assert result.returncode == 1 and key in result.stdout