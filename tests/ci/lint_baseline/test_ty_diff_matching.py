"""Behaviour tests for hunk-aware statement matching and context-verified move pairing in lint_diff."""

from __future__ import annotations

from scripts.ci import lint_baseline
from tests.ci.lint_baseline.helpers import _git, _init_repo, _make_fake_tools


def test_location_aware_diff_prevents_masking_and_annotates_new_line(tmp_path, monkeypatch, capfd):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # 3a: Fixing one invalid-assignment and adding an unrelated identical one elsewhere must fail.
    repo, _ = _init_repo(tmp_path / "swap")
    (repo / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 'x'\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with error in first()")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 1\n"
        "    return a\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "fix first(), add identical error in second()")
    out_swap = tmp_path / "out-swap"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_swap), "--ty-gate",
    ]) == 1
    assert "pkg/mod.py:6:" in (out_swap / "summary.md").read_text(encoding="utf-8-sig")

    # 3b: Keeping the old error and adding a new identical one ABOVE it must annotate the NEW line.
    repo2, _ = _init_repo(tmp_path / "above")
    (repo2 / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "base with error on line 5")
    base2 = _git(repo2, "rev-parse", "HEAD")

    (repo2 / "pkg/mod.py").write_text(
        "def first() -> int:\n"
        "    a: int = 'x'\n"
        "    return 1\n"
        "\n"
        "def second() -> int:\n"
        "    b: int = 'x'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "insert identical error at line 2 above surviving line 6")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    out_above = tmp_path / "out-above"
    capfd.readouterr()
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_above), "--ty-gate",
    ]) == 1
    captured = capfd.readouterr()
    assert "::error file=pkg/mod.py,line=2,title=ty (invalid-assignment)::" in captured.out
    assert "::error file=pkg/mod.py,line=6," not in captured.out
    summary_above = (out_above / "summary.md").read_text(encoding="utf-8-sig")
    assert "pkg/mod.py:2:" in summary_above
    assert "pkg/mod.py:6:" not in summary_above.split("## ruff")[0]

    # 3c: Adding a comment or whitespace edit on a line with a pre-existing error stays grandfathered.
    repo3, _ = _init_repo(tmp_path / "comment-same-line")
    (repo3 / "pkg/mod.py").write_text("BAD: int = 'x'\n", encoding="utf-8")
    _git(repo3, "commit", "-q", "-am", "base error")
    base3 = _git(repo3, "rev-parse", "HEAD")

    (repo3 / "pkg/mod.py").write_text("BAD: int = 'x'  # pre-existing explanation\n", encoding="utf-8")
    _git(repo3, "commit", "-q", "-am", "comment-only edit on error line")
    assert lint_baseline.main([
        "--repo", str(repo3), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base3, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(tmp_path / "out-comment"), "--ty-gate",
    ]) == 0


def test_hunk_aware_diff_grandfathers_edited_and_split_error_lines_while_catching_new_errors(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # (a) Editing a line that already holds an error (`x = lambda _t: False` -> `x = (lambda _t: False)`).
    repo, _ = _init_repo(tmp_path / "edit-line")
    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    x: int = lambda _t: False\n"
        "    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with error on lambda line")
    base_sha = _git(repo, "rev-parse", "HEAD")

    baseline_dir = tmp_path / "edit-baseline"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline_dir),
    ]) == 0

    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    x: int = (lambda _t: False)\n"
        "    return 1\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "parenthesize existing error line")
    for label, bdir in (("warm", baseline_dir), ("cold", tmp_path / "edit-nocache")):
        assert lint_baseline.main([
            "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base_sha, "--baseline-dir", str(bdir),
            "--out-dir", str(tmp_path / f"out-edit-{label}"), "--ty-gate",
        ]) == 0, label
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # (b) Splitting an error line into two lines stays grandfathered in the same hunk.
    repo2, _ = _init_repo(tmp_path / "split-line")
    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair('bad-a', 'bad-b')\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "base with single-line multi-arg error")
    base2 = _git(repo2, "rev-parse", "HEAD")

    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair(\n"
        "        'bad-a',\n"
        "        'bad-b',\n"
        "    )\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "split error call across multiple lines")
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "split-nocache"),
        "--out-dir", str(tmp_path / "out-split"), "--ty-gate",
    ]) == 0

    # (c) Fixing an older error in one hunk still catches a brand-new error in another hunk.
    (repo2 / "pkg/mod.py").write_text(
        "def pair(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def caller() -> int:\n"
        "    return pair(1, 2)\n"
        "\n"
        "def other() -> int:\n"
        "    return pair('new-a', 2)\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "fix old error and introduce new error elsewhere")
    out_new = tmp_path / "out-split-new"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "split-nocache"),
        "--out-dir", str(out_new), "--ty-gate",
    ]) == 1
    assert "pkg/mod.py:8:" in (out_new / "summary.md").read_text(encoding="utf-8-sig")


def test_token_move_second_pass_grandfathers_intra_file_moves_and_module_extractions(tmp_path):
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # (a) Moving a 3-line function with a pre-existing error below a 40-line function within a file.
    repo, _ = _init_repo(tmp_path / "intra-move")
    small_fn = (
        "def small() -> int:\n"
        "    bad: int = 'preexisting'\n"
        "    return 1\n"
    )
    big_body = "".join(f"    v_{i} = {i}\n" for i in range(38))
    big_fn = f"def large() -> int:\n{big_body}    return v_0\n"
    (repo / "pkg/mod.py").write_text(f"{small_fn}\n\n{big_fn}", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "base with small fn above large fn")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text(f"{big_fn}\n\n{small_fn}", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "move small fn below large fn")
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "intra-nocache"),
        "--out-dir", str(tmp_path / "out-intra"), "--ty-gate",
    ]) == 0
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # (b) Extracting a function with a pre-existing error into a new `<stem>/<topic>.py` module
    # without any MOVES entry stays grandfathered, while adding a new error there still fails.
    repo2, _ = _init_repo(tmp_path / "extract-mod")
    (repo2 / "pkg/monolith.py").write_text(
        "def keep() -> int:\n"
        "    return 1\n"
        "\n"
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "base monolith with preexisting error")
    base2 = _git(repo2, "rev-parse", "HEAD")

    baseline2 = tmp_path / "extract-baseline"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "generate", "--out-dir", str(baseline2),
    ]) == 0

    (repo2 / "pkg/monolith.py").write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    (repo2 / "pkg/monolith_pkg").mkdir(parents=True)
    (repo2 / "pkg/monolith_pkg/__init__.py").write_text("", encoding="utf-8")
    (repo2 / "pkg/monolith_pkg/topic.py").write_text(
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "extract function into new module without MOVES")

    for label, bdir in (("warm", baseline2), ("cold", tmp_path / "extract-nocache")):
        assert lint_baseline.main([
            "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
            "diff", "--base-sha", base2, "--baseline-dir", str(bdir),
            "--out-dir", str(tmp_path / f"out-extract-{label}"), "--ty-gate",
        ]) == 0, label
    assert lint_baseline.main([
        "--repo", str(repo2), "--ty-bin", ty_bin, "ty-gate", "--base", base2, "--head", "HEAD",
    ]) == 0

    (repo2 / "pkg/monolith_pkg/topic.py").write_text(
        "def extracted() -> int:\n"
        "    legacy: int = 'moved-out'\n"
        "    brand_new: int = 'regression'\n"
        "    return 2\n",
        encoding="utf-8",
    )
    _git(repo2, "commit", "-q", "-am", "add new error inside extracted module")
    out_extract_reg = tmp_path / "out-extract-reg"
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(baseline2),
        "--out-dir", str(out_extract_reg), "--ty-gate",
    ]) == 1
    assert "pkg/monolith_pkg/topic.py:3:" in (out_extract_reg / "summary.md").read_text(encoding="utf-8-sig")


def test_hunk_statement_matching_catches_adjacent_assignment_error_swap(tmp_path):
    """Fixing one assignment and breaking an adjacent one in the same hunk must still fail."""
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    repo, _ = _init_repo(tmp_path / "adj-swap")
    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    a: int = 'x'\n"
        "    b: int = 1\n"
        "    return b\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "base with error on a")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text(
        "def ok() -> int:\n"
        "    a: int = 1\n"
        "    b: int = 'x'\n"
        "    return a\n",
        encoding="utf-8",
    )
    _git(repo, "commit", "-q", "-am", "fix a and break adjacent b in the same hunk")
    out_swap = tmp_path / "out-adj-swap"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_swap), "--ty-gate",
    ]) == 1
    assert "pkg/mod.py:3:" in (out_swap / "summary.md").read_text(encoding="utf-8-sig")
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 1


def test_move_pairing_does_not_cancel_unrelated_return_annotation_swaps(tmp_path):
    """Identical unmoved `return 'x'` lines across two edited functions must not cancel out."""
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    repo, _ = _init_repo(tmp_path / "ret-swap")
    (repo / "pkg/one.py").write_text("def f() -> int:\n    return 'x'\n", encoding="utf-8")
    (repo / "pkg/two.py").write_text("def g() -> str:\n    return 'x'\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(repo, "commit", "-q", "-m", "base with bad return in f and clean g")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/one.py").write_text("def f() -> str:\n    return 'x'\n", encoding="utf-8")
    (repo / "pkg/two.py").write_text("def g() -> int:\n    return 'x'\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "fix f return annotation and break g return annotation")

    out_ret = tmp_path / "out-ret-swap"
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "no-cache"),
        "--out-dir", str(out_ret), "--ty-gate",
    ]) == 1
    assert "pkg/two.py:2:" in (out_ret / "summary.md").read_text(encoding="utf-8-sig")
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 1


def test_formatting_literal_return_and_isolated_statement_extraction_stay_grandfathered(tmp_path):
    """Parenthesizing `return ""` and extracting a single statement into an empty file stay green."""
    from ty import find_ty_bin

    ty_bin = find_ty_bin()
    ruff_bin, _ = _make_fake_tools(tmp_path)

    # (a) Formatting-only edit on a statement with only keywords/empty-string literal.
    repo, _ = _init_repo(tmp_path / "fmt-lit")
    (repo / "pkg/mod.py").write_text('def f() -> int:\n    return ""\n', encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "base with bad empty-string return")
    base_sha = _git(repo, "rev-parse", "HEAD")

    (repo / "pkg/mod.py").write_text('def f() -> int:\n    return ("")\n', encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "parenthesize empty-string return")
    assert lint_baseline.main([
        "--repo", str(repo), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base_sha, "--baseline-dir", str(tmp_path / "fmt-nocache"),
        "--out-dir", str(tmp_path / "out-fmt"), "--ty-gate",
    ]) == 0
    assert lint_baseline.main([
        "--repo", str(repo), "--ty-bin", ty_bin, "ty-gate", "--base", base_sha, "--head", "HEAD",
    ]) == 0

    # (b) Extracting an isolated module-level statement alone into a new file (no neighbors).
    repo2, _ = _init_repo(tmp_path / "iso-extract")
    (repo2 / "pkg/mod.py").write_text(
        "A = 1\nBAD: int = 'x'\nB = 2\n", encoding="utf-8"
    )
    _git(repo2, "commit", "-q", "-am", "base with module-level BAD between A and B")
    base2 = _git(repo2, "rev-parse", "HEAD")

    (repo2 / "pkg/mod.py").write_text("A = 1\nB = 2\n", encoding="utf-8")
    (repo2 / "pkg/extracted_const.py").write_text("BAD: int = 'x'\n", encoding="utf-8")
    _git(repo2, "add", "--all")
    _git(repo2, "commit", "-q", "-m", "extract isolated BAD assignment into new module")
    assert lint_baseline.main([
        "--repo", str(repo2), "--ruff-bin", ruff_bin, "--ty-bin", ty_bin,
        "diff", "--base-sha", base2, "--baseline-dir", str(tmp_path / "iso-nocache"),
        "--out-dir", str(tmp_path / "out-iso"), "--ty-gate",
    ]) == 0
    assert lint_baseline.main([
        "--repo", str(repo2), "--ty-bin", ty_bin, "ty-gate", "--base", base2, "--head", "HEAD",
    ]) == 0
