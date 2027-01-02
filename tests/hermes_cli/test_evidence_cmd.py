"""``hermes evidence``: a captured handoff reopens from the profile and re-checks itself.

Fixtures are synthetic: a throwaway git checkout, a Playwright-style JUnit report naming a
screenshot and a video it never wrote, and a plan file.
"""

import json
import subprocess

from hermes_cli.main import _build_cli_parser

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


def _run(capsys, *argv):
    parser, _ = _build_cli_parser()
    args = parser.parse_args(["evidence", *argv])
    code = args.func(args)
    out, err = capsys.readouterr()
    return code, out, err


def _project(tmp_path):
    repo = tmp_path / "shop"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "checkout.spec.ts").write_text("test('pays', () => {})\n", encoding="utf-8")
    (repo / ".gitignore").write_text("test-results/\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.email=t@example.invalid", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    results = repo / "test-results"
    results.mkdir()
    (results / "pays-failed.png").write_bytes(_PNG)
    (results / "junit.xml").write_text(
        '<testsuites><testsuite name="checkout">'
        '<testcase classname="checkout.spec.ts" name="pays" file="tests/checkout.spec.ts" line="7">'
        '<failure message="expected Paid, got Declined">at tests/checkout.spec.ts:7:3</failure>'
        "<system-out>[[ATTACHMENT|pays-failed.png]]\n[[ATTACHMENT|pays-video.webm]]</system-out>"
        "</testcase>"
        '<testcase classname="checkout.spec.ts" name="lists cart" file="tests/checkout.spec.ts" line="3"/>'
        "</testsuite></testsuites>")
    (tmp_path / "plan.md").write_text("# Fix declined payments\n", encoding="utf-8")
    return repo


def test_reopened_manifest_points_at_failing_test_and_screenshot_and_reports_missing_video(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = _project(tmp_path)
    code, _, err = _run(capsys, "capture", "--name", "checkout", "--project", str(repo),
                        "--plan", str(tmp_path / "plan.md"),
                        "--junit", str(repo / "test-results" / "junit.xml"))
    assert code == 0, err
    # The test output directory is wiped (the next run, a cleanup) before anyone reviews it.
    subprocess.run(["rm", "-rf", str(repo / "test-results")], check=True)

    code, out, _ = _run(capsys, "show", "checkout", "--json")
    shown = json.loads(out)
    failing = [t for t in shown["tests"] if t["outcome"] == "failed"]
    assert [(t["file"], t["line"]) for t in failing] == [("tests/checkout.spec.ts", 7)]
    by_kind = {e["kind"]: e for e in shown["evidence"] if e["test"] == failing[0]["id"]}
    assert by_kind["screenshot"]["status"] == "ok"
    assert by_kind["screenshot"]["stored"].startswith(str(tmp_path / "home" / "evidence"))
    assert by_kind["video"]["status"] == "unavailable"
    assert any("video" in o for o in shown["omissions"])
    assert shown["code"]["status"] == "ok" and shown["plan"]["status"] == "ok"

    _, text, _ = _run(capsys, "show", "checkout")
    assert "FAIL tests/checkout.spec.ts:7" in text and "[unavailable]" in text


def test_code_and_plan_edits_read_changed_since_capture_and_other_profiles_see_nothing(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = _project(tmp_path)
    _run(capsys, "capture", "--name", "checkout", "--project", str(repo),
         "--plan", str(tmp_path / "plan.md"), "--expect", "video")
    (repo / "tests" / "checkout.spec.ts").write_text("test('pays', () => { retry() })\n", encoding="utf-8")
    (tmp_path / "plan.md").write_text("# Fix declined payments\n- retry once\n", encoding="utf-8")

    _, out, _ = _run(capsys, "show", "checkout", "--json")
    shown = json.loads(out)
    assert shown["code"]["status"] == "changed since capture"
    assert shown["plan"]["status"] == "changed since capture"
    assert "no video was captured" in shown["omissions"]

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other-profile"))
    code, _, err = _run(capsys, "show", "checkout")
    assert code == 1 and "No evidence named" in err
