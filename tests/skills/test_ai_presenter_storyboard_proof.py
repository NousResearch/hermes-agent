"""Recap storyboard proof: source changes mark scenes stale, missing photos are
labelled placeholders, and a rejected proof keeps paid generation blocked."""
import json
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


def test_rejected_or_generic_proof_blocks_preflight_remote_generation(tmp_path):
    board = _trip(tmp_path)
    data = json.loads(board.read_text(encoding="utf-8-sig"))
    data["scenes"].append({"id": "s4", "facts": [], "duration_s": 2, "caption": "Fun!",
                           "narration": "What an unforgettable amazing wonderful trip it was."})
    board.write_text(json.dumps(data), encoding="utf-8")
    refused = _run("approve", str(board))
    assert refused.returncode == 1 and "generic scene" in refused.stderr
    assert "narration needs" in refused.stderr

    assert _run("reject", str(board), "--note", "too generic").returncode == 0
    image = tmp_path / "presenter.png"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=600x600",
                    "-frames:v", "1", str(image)], check=True, stdin=subprocess.DEVNULL)
    job = {"input": {"topic": "trip recap", "presenter_image": str(image),
                     "rights_confirmed": True, "adult_presenter_confirmed": True,
                     "remote_upload_approved": True, "supporting_media": []},
           "manual_input_review": {"image_viewed": True, "single_clear_face": True,
                                   "image_has_no_unwanted_text": True},
           "creative": {"duration_target_s": 30, "width": 1080, "height": 1920, "fps": 30},
           "artifacts": {"storyboard": "storyboard.json"}}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    pre = subprocess.run([sys.executable, str(SCRIPTS / "preflight.py"),
                          str(tmp_path / "job.json")], capture_output=True, text=True,
                         encoding="utf-8", stdin=subprocess.DEVNULL, check=False)
    out = json.loads(pre.stdout)
    assert out["ok"] is True and out["remote_ready"] is False
    assert any("storyboard proof is rejected" in b for b in out["remote_blockers"])
