"""Invariants for the authoritative project-tree builder (tui_gateway.project_tree).

These assert structural contracts (worktree folding, kanban collapse, lane id
scheme, membership union) rather than snapshots, so routine data changes don't
break them.
"""

from __future__ import annotations

import pytest

from tui_gateway import project_tree as pt

_SID = 0


def _session(cwd, *, branch="", repo_root="", **over):
    global _SID
    _SID += 1
    row = {
        "id": f"s{_SID}",
        "cwd": cwd,
        "git_branch": branch,
        "git_repo_root": repo_root,
        "started_at": 1000,
        "last_active": 1000,
        "title": None,
        "preview": None,
        "source": "cli",
    }
    row.update(over)
    return row


def _project(pid, name, folders, **over):
    row = {
        "id": pid,
        "name": name,
        "primary_path": folders[0] if folders else None,
        "archived": False,
        "folders": [{"path": p, "is_primary": i == 0} for i, p in enumerate(folders)],
    }
    row.update(over)
    return row


def _resolver(mapping):
    """Build a resolve() from {cwd: (repo_root, worktree_root)}."""

    def resolve(cwd):
        hit = mapping.get(cwd)
        if not hit:
            return None
        return {"repo_root": hit[0], "worktree_root": hit[1]}

    return resolve


def _lane_ids(project):
    return [g["id"] for repo in project["repos"] for g in repo["groups"]]


def _home(tree):
    """The Home bucket, or None when nothing was left unplaced."""
    return next((p for p in tree["projects"] if p["id"] == pt.NO_PROJECT_ID), None)


def _home_session_ids(tree):
    home = _home(tree)
    return [s["id"] for s in _sessions_of(home)] if home else []


def _sessions_of(project):
    return [s for repo in project["repos"] for g in repo["groups"] for s in g["sessions"]]


def _real_project_ids(tree):
    """Project ids excluding the Home bucket (which is always present when any
    session went unplaced, so asserting on it in every test would be noise)."""
    return [p["id"] for p in tree["projects"] if p["id"] != pt.NO_PROJECT_ID]


# ---------------------------------------------------------------------------


def test_main_checkout_groups_by_recorded_branch_with_stable_lane_ids():
    resolve = _resolver({"/repo": ("/repo", "/repo")})
    sessions = [
        _session("/repo", branch="main"),
        _session("/repo", branch="feature"),
    ]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = next(p for p in tree["projects"] if p["id"] == "/repo")

    assert project["isAuto"] is True
    assert _lane_ids(project) == ["/repo::branch::main", "/repo::branch::feature"]
    # Trunk sorts ahead of the feature branch; both live in the main checkout.
    assert [g["label"] for repo in project["repos"] for g in repo["groups"]] == ["main", "feature"]
    assert all(g["isMain"] for repo in project["repos"] for g in repo["groups"])


def test_linked_worktrees_fold_under_their_common_repo_root():
    # The linked worktree's own toplevel is /elsewhere/wt, but its COMMON root is
    # /repo, so it must group under /repo (not as a separate project).
    resolve = _resolver(
        {
            "/repo": ("/repo", "/repo"),
            "/elsewhere/wt": ("/repo", "/elsewhere/wt"),
        }
    )
    sessions = [
        _session("/repo", branch="main"),
        _session("/elsewhere/wt", branch="feature"),
    ]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)

    assert [p["id"] for p in tree["projects"]] == ["/repo"]
    project = tree["projects"][0]
    assert project["repos"][0]["id"] == "/repo"
    lane_ids = _lane_ids(project)
    assert "/repo::branch::main" in lane_ids
    # Linked worktree lane is keyed by the worktree path and is not main.
    linked = next(g for repo in project["repos"] for g in repo["groups"] if not g["isMain"])
    assert linked["id"] == "/elsewhere/wt"
    assert linked["path"] == "/elsewhere/wt"


def test_overview_orders_lanes_by_recency_not_alphabetically():
    # Two linked-worktree lanes under one common repo root whose ALPHABETICAL
    # order (wt-aaa, wt-zzz) is the OPPOSITE of their activity order (wt-zzz is
    # the more recently active). The overview (hydrate=False) empties lane
    # session arrays for payload slimness — but the lane sort must still run on
    # real recency, matching the drill-in (hydrate=True) order, not collapse to
    # alphabetical because the rows were dropped before sorting.
    resolve = _resolver(
        {
            "/repo": ("/repo", "/repo"),
            "/wt-aaa": ("/repo", "/wt-aaa"),
            "/wt-zzz": ("/repo", "/wt-zzz"),
        }
    )
    sessions = [
        _session("/repo", branch="main", last_active=5000),
        _session("/wt-aaa", last_active=1000),  # alphabetically first, older
        _session("/wt-zzz", last_active=9000),  # alphabetically last, newer
    ]

    def _non_trunk_labels(hydrate):
        tree = pt.build_tree([], sessions, [], resolve, hydrate=hydrate)
        project = tree["projects"][0]
        return [
            g["label"]
            for repo in project["repos"]
            for g in repo["groups"]
            if not g["isMain"]
        ]

    # Overview path: recency order (newer first), NOT alphabetical.
    assert _non_trunk_labels(hydrate=False) == ["wt-zzz", "wt-aaa"]
    # Drill-in path already sorts by recency — the two paths must agree.
    assert _non_trunk_labels(hydrate=True) == ["wt-zzz", "wt-aaa"]


def test_kanban_task_worktrees_collapse_into_one_bucket():
    resolve = _resolver(
        {
            "/repo": ("/repo", "/repo"),
            "/repo/.worktrees/t_aaaaaaaa": ("/repo", "/repo/.worktrees/t_aaaaaaaa"),
            "/repo/.worktrees/t_bbbbbbbb": ("/repo", "/repo/.worktrees/t_bbbbbbbb"),
        }
    )
    sessions = [
        _session("/repo", branch="main"),
        _session("/repo/.worktrees/t_aaaaaaaa"),
        _session("/repo/.worktrees/t_bbbbbbbb"),
    ]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = tree["projects"][0]
    kanban = [g for repo in project["repos"] for g in repo["groups"] if g.get("isKanban")]

    assert len(kanban) == 1
    assert kanban[0]["id"] == "/repo::kanban"
    assert kanban[0]["path"] == "/repo/.worktrees"
    assert len(kanban[0]["sessions"]) == 2
    # The bucket sorts below the real main branch.
    assert _lane_ids(project)[-1] == "/repo::kanban"


def test_user_worktree_under_dotworktrees_is_its_own_lane_not_kanban():
    # A user "New worktree" lives at <repo>/.worktrees/<slug> (no t_ id), so it
    # must NOT collapse into the kanban bucket — it gets its own linked lane.
    resolve = _resolver(
        {
            "/repo": ("/repo", "/repo"),
            "/repo/.worktrees/test-gui-stuff": ("/repo", "/repo/.worktrees/test-gui-stuff"),
        }
    )
    sessions = [
        _session("/repo", branch="main"),
        _session("/repo/.worktrees/test-gui-stuff", branch="hermes/test-gui-stuff"),
    ]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = tree["projects"][0]
    lanes = {g["id"]: g for repo in project["repos"] for g in repo["groups"]}

    assert "/repo/.worktrees/test-gui-stuff" in lanes
    assert not lanes["/repo/.worktrees/test-gui-stuff"].get("isKanban")
    assert "/repo::kanban" not in lanes


def test_unrecorded_and_recorded_main_share_one_lane():
    # Empty git_branch (historical sessions) folds into the same trunk lane as
    # sessions that recorded branch "main" — no duplicate "main".
    resolve = _resolver({"/repo": ("/repo", "/repo")})
    sessions = [_session("/repo", branch=""), _session("/repo", branch="main")]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = tree["projects"][0]
    main_lanes = [g for repo in project["repos"] for g in repo["groups"] if g["label"] == "main"]

    assert len(main_lanes) == 1
    assert main_lanes[0]["id"] == "/repo::branch::main"
    assert len(main_lanes[0]["sessions"]) == 2


def test_main_checkout_detected_when_roots_differ_only_in_path_spelling():
    # The two roots come from DIFFERENT git probes: `rev-parse --show-toplevel`
    # emits forward slashes, while the `--git-common-dir` path goes through
    # os.path.dirname and keeps Windows backslashes. The main checkout must be
    # recognized by path IDENTITY, not by raw string equality — otherwise the
    # repo's own checkout is misread as a linked worktree and the sidebar shows
    # both a dir-labeled lane and a branch-labeled "main" lane for one checkout.
    resolve = _resolver(
        {
            "C:/repo": ("C:\\repo", "C:/repo"),
        }
    )
    sessions = [_session("C:/repo", branch="main")]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = next(p for p in tree["projects"] if pt._path_key(p["id"]) == pt._path_key("C:/repo"))
    lanes = [g for repo in project["repos"] for g in repo["groups"]]

    assert len(lanes) == 1
    assert lanes[0]["isMain"] is True
    # Labeled by branch (a main checkout), never by the directory basename.
    assert lanes[0]["label"] == "main"


def test_main_and_linked_worktree_do_not_duplicate_one_checkout():
    # End-to-end shape of the reported bug: the repo's own checkout plus a real
    # linked worktree. Mixed separators across probes must still yield exactly
    # one lane per checkout — a branch lane for main, a dir lane for the linked
    # worktree — not three lanes for two checkouts.
    resolve = _resolver(
        {
            "C:/repo": ("C:\\repo", "C:/repo"),
            "C:/repo-wt": ("C:\\repo", "C:/repo-wt"),
        }
    )
    sessions = [_session("C:/repo", branch="main"), _session("C:/repo-wt", branch="feature")]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = next(p for p in tree["projects"] if pt._path_key(p["id"]) == pt._path_key("C:/repo"))
    lanes = [g for repo in project["repos"] for g in repo["groups"]]

    assert len(lanes) == 2
    assert [g["label"] for g in lanes] == ["main", "repo-wt"]
    assert [g["isMain"] for g in lanes] == [True, False]


def test_persisted_repo_root_used_when_no_live_probe():
    # No resolver (remote backend): fall back to the persisted git_repo_root and
    # split the main checkout by the session's recorded branch.
    sessions = [_session("/repo/src", branch="main", repo_root="/repo")]

    tree = pt.build_tree([], sessions, [], resolve=None, hydrate=True)
    project = next(p for p in tree["projects"] if p["id"] == "/repo")

    assert _lane_ids(project) == ["/repo::branch::main"]


def test_non_git_cwd_preserves_legacy_workspace_grouping():
    # Before first-class Projects, every non-empty session cwd appeared as a
    # workspace even when it was not a git repo. Historical sessions must keep
    # that grouping instead of falling through to the flat Sessions list.
    legacy = _session("/work/notes", title="Research notes")

    tree = pt.build_tree([], [legacy], [], resolve=lambda _cwd: None, hydrate=True)

    assert [p["id"] for p in tree["projects"]] == ["/work/notes"]
    project = tree["projects"][0]
    assert project["isAuto"] is True
    assert project["label"] == "notes"
    assert project["sessionCount"] == 1
    # Branch-style lane id (#53329): keying this lane by the raw path used to
    # fork a duplicate lane against the live overlay's `::branch::main` id.
    assert _lane_ids(project) == ["/work/notes::branch::main"]
    assert tree["scoped_session_ids"] == [legacy["id"]]


def test_equivalent_windows_cwds_collapse_into_one_auto_project():
    sessions = [
        _session("C:/work/notes"),
        _session(r"c:\WORK\notes"),
        _session("C:/work/notes/"),
    ]

    tree = pt.build_tree([], sessions, [], resolve=lambda _cwd: None, hydrate=True)

    assert len(tree["projects"]) == 1
    project = tree["projects"][0]
    assert project["id"] == "C:/work/notes"
    assert project["sessionCount"] == 3
    assert len(project["repos"]) == 1
    assert len(project["repos"][0]["groups"]) == 1
    assert len(project["repos"][0]["groups"][0]["sessions"]) == 3


def test_windows_path_identity_preserves_explicit_project_priority():
    explicit = _project("p_notes", "Notes", ["C:/Work/Notes"])
    session = _session("c:\\work\\notes\\")

    tree = pt.build_tree([explicit], [session], [], resolve=lambda _cwd: None, hydrate=True)

    assert [p["id"] for p in tree["projects"]] == ["p_notes"]
    assert tree["projects"][0]["sessionCount"] == 1
    assert tree["scoped_session_ids"] == [session["id"]]


def test_wsl_localhost_cwds_collapse_into_one_auto_project():
    # Root-relative WSL spellings (single leading backslash) are Windows paths,
    # so case/separator variants collapse instead of spawning duplicate autos.
    sessions = [
        _session(r"\wsl.localhost\Ubuntu\home\alice\proj"),
        _session("//wsl.localhost/Ubuntu/home/alice/PROJ"),
    ]

    tree = pt.build_tree([], sessions, [], resolve=lambda _cwd: None, hydrate=True)

    assert len(tree["projects"]) == 1
    assert tree["projects"][0]["sessionCount"] == 2


def test_extended_unc_folder_owns_git_paths_without_duplicating_the_repo():
    folder = r"\\?\UNC\Files.Example.Invalid\team\repo"
    explicit = _project("p_remote", "Remote", [folder])
    session = _session("//files.example.invalid/team/repo")

    tree = pt.build_tree([explicit], [session], [], resolve=lambda _cwd: None, hydrate=True)

    project, = tree["projects"]
    assert project["id"] == "p_remote"
    assert project["sessionIds"] == [session["id"]]
    assert len(project["repos"]) == 1


@pytest.mark.platforms("windows")
def test_nested_share_worktrees_remain_folder_targets_without_a_git_probe():
    repo = "//host/share/repo"
    worktree = repo + "/.claude/worktrees/t_abc12345"
    sessions = [_session(worktree + "/src", repo_root=repo), _session(repo + "/pkg", repo_root=repo)]
    tree = pt.build_tree([_project("p_share", "Share", [repo])], sessions, [], hydrate=True)
    project, = tree["projects"]
    repo_tree, = project["repos"]
    groups = {group["path"]: group for group in repo_tree["groups"]}
    assert groups[repo]["isMain"]
    nested = groups[worktree]
    assert not nested["isMain"] and not nested["isGit"] and not nested.get("isKanban")


@pytest.mark.platforms("windows")
def test_reused_share_checkout_does_not_overwrite_the_recorded_repository():
    first, second = "//host/share/first", "//host/share/second"
    checkout = "//host/share/linked"
    rows = [_session(checkout, repo_root=root) for root in (first, second)]
    current = _resolver({checkout: (second, checkout)})
    tree = pt.build_tree([_project("p_share", "Team", ["//host/share"])], rows, [], resolve=current, hydrate=True)
    project, = tree["projects"]
    repos = {repo["path"]: repo for repo in project["repos"]}
    assert {path for path, repo in repos.items() if repo["sessionCount"]} == {first, second}
    assert len({repos[path]["groups"][0]["id"] for path in (first, second)}) == 2
    for row in rows:
        root = row["git_repo_root"]
        assert pt._session_repo_root(row, current) == root
        assert repos[root]["groups"][0]["sessions"] == [row]


@pytest.mark.platforms("windows")
def test_unc_sibling_name_does_not_prove_a_checkout_was_deleted():
    root = "//host/share/repo"
    sibling = root + "-topic"
    projects = pt.build_tree([], [_session(sibling)], [], resolve=_resolver({root: (root, root)}), hydrate=True)
    project, = projects["projects"]
    assert project["path"] == sibling

    wsl = "//wsl.localhost/Ubuntu/repo"
    worktree = "//wsl$/Ubuntu/repo/.worktrees/fix"
    sessions = [_session(worktree + "/src", repo_root=wsl), _session("//wsl$/Ubuntu/repo/pkg", repo_root=wsl)]
    tree = pt.build_tree([_project("p_wsl", "WSL", ["//wsl$/Ubuntu/repo"])], sessions, [], hydrate=True)
    project, = tree["projects"]
    assert project["sessionCount"] == 2
    repo, = project["repos"]
    groups = {group["path"]: group for group in repo["groups"]}
    assert groups[wsl]["isMain"]
    assert not groups[worktree]["isMain"] and not groups[worktree]["isGit"]


def test_posix_path_identity_remains_case_sensitive():
    explicit = _project("p_notes", "Notes", ["/Work/Notes"])
    session = _session("/work/notes")

    tree = pt.build_tree([explicit], [session], [], resolve=lambda _cwd: None, hydrate=True)

    assert [(p["id"], p["sessionCount"]) for p in tree["projects"]] == [
        ("p_notes", 0),
        ("/work/notes", 1),
    ]


def test_unicode_normalization_forms_share_one_project_identity():
    # The same on-disk folder can reach the tree as different byte strings:
    # macOS file pickers emit NFD ("a" + U+030A) while typed paths and
    # os.getcwd() are usually NFC (U+00E5). Identity comparison must treat
    # them as one path or the project renders empty (#65014).
    import unicodedata

    nfc = unicodedata.normalize("NFC", "/projects/sv/bist\u00e5nd")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd  # premise: distinct byte strings for the same folder

    explicit = _project("p_bistand", "Bist\u00e5nd", [nfc])
    session = _session(nfd)

    tree = pt.build_tree([explicit], [session], [], resolve=lambda _cwd: None, hydrate=True)

    project = next(p for p in tree["projects"] if p["id"] == "p_bistand")
    assert project["sessionCount"] == 1
    # No stray auto-project for the NFD spelling of the same folder.
    assert not any(p.get("isAuto") and "bist" in str(p["id"]) for p in tree["projects"])


def test_windows_unicode_normalization_and_case_share_one_identity():
    import unicodedata

    folder_nfc = unicodedata.normalize("NFC", "D:/Projects/SV/Bist\u00e5nd")
    cwd_nfd = unicodedata.normalize("NFD", "d:/projects/sv/bist\u00e5nd")
    assert folder_nfc != cwd_nfd

    explicit = _project("p_sv", "SV", [folder_nfc])
    session = _session(cwd_nfd)

    tree = pt.build_tree([explicit], [session], [], resolve=lambda _cwd: None, hydrate=True)

    project = next(p for p in tree["projects"] if p["id"] == "p_sv")
    assert project["sessionCount"] == 1


def test_explicit_project_claims_sessions_and_beats_auto():
    project = _project("p_app", "App", ["/www/app"])
    resolve = _resolver(
        {
            "/www/app": ("/www/app", "/www/app"),
            "/www/other": ("/www/other", "/www/other"),
        }
    )
    sessions = [
        _session("/www/app", branch="main"),
        _session("/www/other", branch="main"),
    ]

    tree = pt.build_tree([project], sessions, [], resolve, hydrate=True)

    explicit = next(p for p in tree["projects"] if p["id"] == "p_app")
    assert explicit["isAuto"] is False
    assert explicit["sessionCount"] == 1
    # The unowned /www/other session becomes its own auto project.
    assert any(p["id"] == "/www/other" and p["isAuto"] for p in tree["projects"])


def test_scoped_session_ids_is_union_of_placed_sessions():
    project = _project("p_app", "App", ["/www/app"])
    resolve = _resolver(
        {
            "/www/app": ("/www/app", "/www/app"),
            "/www/repo": ("/www/repo", "/www/repo"),
        }
    )
    owned = _session("/www/app", branch="main")
    auto = _session("/www/repo", branch="main")
    homeless = _session(None)  # no cwd -> the Home bucket

    tree = pt.build_tree([project], [owned, auto, homeless], [], resolve, hydrate=True)

    assert set(tree["scoped_session_ids"]) == {owned["id"], auto["id"], homeless["id"]}
    assert _home_session_ids(tree) == [homeless["id"]]


def test_overview_drops_session_rows_but_keeps_counts_and_previews():
    resolve = _resolver({"/repo": ("/repo", "/repo")})
    sessions = [_session("/repo", branch="main") for _ in range(4)]

    tree = pt.build_tree([], sessions, [], resolve, preview_limit=3, hydrate=False)
    project = tree["projects"][0]

    assert project["sessionCount"] == 4
    assert len(project["previewSessions"]) == 3
    # The claimed-id set stays complete in overview mode; it is the renderer's ONE owner.
    assert sorted(project["sessionIds"]) == sorted(s["id"] for s in sessions)
    # Lanes carry structure + counts but no rows in overview mode.
    assert all(g["sessions"] == [] for repo in project["repos"] for g in repo["groups"])
    assert project["repos"][0]["sessionCount"] == 4


def test_discovered_repo_with_no_sessions_becomes_zero_session_project():
    discovered = [{"root": "/www/fresh", "label": "fresh", "sessions": 0, "last_active": 5}]

    tree = pt.build_tree([], [], discovered, resolve=None, hydrate=False)

    fresh = next(p for p in tree["projects"] if p["id"] == "/www/fresh")
    assert fresh["isAuto"] is True
    assert fresh["sessionCount"] == 0
    assert fresh["repos"][0]["groups"] == []


def test_seeded_folder_repo_does_not_duplicate_a_session_derived_repo():
    # When a folder already has sessions (same git root), seeding must not add a
    # second repo for the same path.
    project = _project("p_app", "App", ["/www/app"])
    resolve = _resolver({"/www/app": ("/www/app", "/www/app")})
    sessions = [_session("/www/app", branch="main")]

    tree = pt.build_tree([project], sessions, [], resolve, hydrate=True)

    node = next(p for p in tree["projects"] if p["id"] == "p_app")
    assert [r["path"] for r in node["repos"]] == ["/www/app"]


def test_explicit_project_sends_its_declared_folders_apart_from_filed_session_lanes():
    # A chat filed into a project keeps its cwd, which still becomes a repo lane of the project
    # (#164194). `folders` tells clients what the project owns; auto projects and Home have none.
    project = _project("p_app", "App", ["/www/app", "/www/app-docs"])
    filed = _session("/home/me", project_id="p_app")
    loose = _session("/srv/loose", branch="main", repo_root="/srv/loose")
    resolve = _resolver({"/srv/loose": ("/srv/loose", "/srv/loose")})

    tree = pt.build_tree([project], [filed, loose], [], resolve, hydrate=True, exists=lambda _p: True)

    node = next(p for p in tree["projects"] if p["id"] == "p_app")
    assert node["folders"] == ["/www/app", "/www/app-docs"]
    assert "/home/me" in [r["path"] for r in node["repos"]]
    assert all("folders" not in p for p in tree["projects"] if p["id"] != "p_app")


def test_nested_project_folders_pick_the_deepest_match():
    # The folder index must resolve a session to its most-specific (deepest)
    # project folder, not just any ancestor.
    outer = _project("p_outer", "Outer", ["/work"])
    inner = _project("p_inner", "Inner", ["/work/app"])
    resolve = _resolver(
        {
            "/work/app": ("/work/app", "/work/app"),
            "/work/other": ("/work/other", "/work/other"),
        }
    )

    tree = pt.build_tree(
        [outer, inner],
        [_session("/work/app", branch="main"), _session("/work/other", branch="main")],
        [],
        resolve,
        hydrate=True,
    )
    by_id = {p["id"]: p for p in tree["projects"]}

    assert by_id["p_inner"]["sessionCount"] == 1  # /work/app → deepest folder wins
    assert by_id["p_outer"]["sessionCount"] == 1  # /work/other → only the outer project


def test_junk_root_never_becomes_an_auto_project():
    # A session whose git root is HERMES_HOME (config/state) must not spawn a
    # phantom project; it lands in the Home bucket. A real repo alongside it
    # still groups normally.
    resolve = _resolver(
        {
            "/home/me/.hermes": ("/home/me/.hermes", "/home/me/.hermes"),
            "/www/app": ("/www/app", "/www/app"),
        }
    )
    junk = _session("/home/me/.hermes", branch="main")
    real = _session("/www/app", branch="main")
    is_junk = lambda root: root == "/home/me/.hermes"

    tree = pt.build_tree([], [junk, real], [], resolve, hydrate=True, is_junk_root=is_junk)

    assert _real_project_ids(tree) == ["/www/app"]
    assert _home_session_ids(tree) == [junk["id"]]
    assert real["id"] in tree["scoped_session_ids"]


def test_broad_default_non_git_cwd_stays_unscoped():
    detached = _session("/home/test/.hermes")

    tree = pt.build_tree(
        [],
        [detached],
        [],
        resolve=lambda _cwd: None,
        hydrate=True,
        is_junk_cwd=lambda path: path in {"/home/test", "/home/test/.hermes"},
    )

    assert _real_project_ids(tree) == []
    assert _home_session_ids(tree) == [detached["id"]]


def test_deleted_sibling_worktree_folds_into_parent_home_checkout():
    # A deleted <repo>-<suffix> worktree leaves its session with an unresolvable
    # cwd and no persisted root. It joins the parent's trunk lane — no dead-path
    # lane, no phantom project.
    resolve = _resolver({"/www/hermes-agent": ("/www/hermes-agent", "/www/hermes-agent")})
    sessions = [
        _session("/www/hermes-agent", branch="main"),
        _session("/www/hermes-agent-session-links"),
    ]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    project = tree["projects"][0]

    assert [p["id"] for p in tree["projects"]] == ["/www/hermes-agent"]
    assert _lane_ids(project) == ["/www/hermes-agent::branch::main"]
    main = project["repos"][0]["groups"][0]
    assert main["isMain"] and main["path"] == "/www/hermes-agent"
    assert len(main["sessions"]) == 2


def test_existing_non_git_workspace_still_becomes_a_project():
    # The existence guard keys on the DIRECTORY, not on git-ness: a plain folder
    # that's still on disk is a legitimate workspace and must keep its project.
    sessions = [_session("/www/notes")]

    tree = pt.build_tree([], sessions, [], lambda _cwd: None, hydrate=True, exists=lambda _p: True)

    assert [p["id"] for p in tree["projects"]] == ["/www/notes"]


def test_git_lanes_are_flagged_is_git():
    # Every placement backed by a git probe (or a persisted repo root, when no
    # probe ran) marks its lane isGit, so the renderer can offer branch
    # switching only where `git switch` can actually run.
    probed = pt.build_tree(
        [], [_session("/repo", branch="main")], [], _resolver({"/repo": ("/repo", "/repo")}), hydrate=True)
    persisted = pt.build_tree(
        [], [_session("/repo", branch="main", repo_root="/repo")], [], None, hydrate=True)

    for tree in (probed, persisted):
        lane = tree["projects"][0]["repos"][0]["groups"][0]
        assert lane["isMain"] and lane["isGit"]


def test_non_git_heuristic_lane_is_flagged_not_git():
    # The path-only heuristic lane for a plain folder keeps the project and the
    # lane (pinned above), but carries isGit=False so the renderer never runs
    # `git switch <folder-name>` and dies with "not a git repository" (#61362).
    tree = pt.build_tree([], [_session("/www/notes")], [], lambda _cwd: None, hydrate=True)

    lane = tree["projects"][0]["repos"][0]["groups"][0]
    assert lane["isMain"] and lane["id"] == "/www/notes::branch::main"
    assert lane["isGit"] is False


def test_stale_persisted_repo_root_does_not_become_a_project():
    # A session carrying a git_repo_root whose repo has since been deleted must
    # not resurrect it as a project on the strength of the persisted value alone.
    stale = _session("/tmp/gone/sub", repo_root="/tmp/gone")

    tree = pt.build_tree([], [stale], [], lambda _cwd: None, hydrate=True, exists=lambda _p: False)

    assert _real_project_ids(tree) == []
    assert _home_session_ids(tree) == [stale["id"]]


def test_exists_defaults_to_keeping_everything():
    # Omitting `exists` (remote backends, which can't stat) preserves the old
    # behavior: guessing "gone" would wrongly hide a project on the other host.
    sessions = [_session("/remote/workspace")]

    tree = pt.build_tree([], sessions, [], lambda _cwd: None, hydrate=True)

    assert [p["id"] for p in tree["projects"]] == ["/remote/workspace"]


def test_sibling_probe_is_bounded():
    # Each miss costs a git invocation, and this runs per session, so a deeply
    # nested unresolvable cwd must not fan out into an unbounded probe storm.
    probed = []

    def resolve(cwd):
        probed.append(cwd)

    assert pt._probe_sibling_worktree("/a-b-c/d-e-f/g-h-i/j-k-l", resolve) == ""
    assert len(probed) <= pt._MAX_SIBLING_PROBES


def test_home_bucket_leads_the_tree_and_is_lossless():
    # Every session a project didn't claim belongs to Home, and Home leads the
    # list — so the grouped view shows the same set of sessions as flat Recents.
    resolve = _resolver({"/www/app": ("/www/app", "/www/app"), "/home/me": ("/home/me", "/home/me")})
    owned = _session("/www/app", branch="main")
    cwdless = _session(None)
    junked = _session("/home/me", branch="main")

    tree = pt.build_tree(
        [],
        [owned, cwdless, junked],
        [],
        resolve,
        hydrate=True,
        is_junk_root=lambda root: root == "/home/me",
    )

    assert tree["projects"][0]["id"] == pt.NO_PROJECT_ID
    assert set(_home_session_ids(tree)) == {cwdless["id"], junked["id"]}
    assert {s["id"] for p in tree["projects"] for s in _sessions_of(p)} == {
        owned["id"],
        cwdless["id"],
        junked["id"],
    }


def test_colliding_repo_basenames_disambiguate_labels():
    resolve = _resolver(
        {
            "/x/proj": ("/x/proj", "/x/proj"),
            "/y/proj": ("/y/proj", "/y/proj"),
        }
    )
    sessions = [_session("/x/proj", branch="main"), _session("/y/proj", branch="main")]

    tree = pt.build_tree([], sessions, [], resolve, hydrate=True)
    labels = sorted(p["label"] for p in tree["projects"])

    assert labels == ["x/proj", "y/proj"]


def test_heuristic_lane_ids_for_kanban_and_wt_suffix_are_unchanged():
    """The branch-style id applies ONLY to the plain-folder fallback.

    Kanban worktrees keep the ::kanban id and `<repo>-wt-<slug>` folders keep
    the raw-path lane key so existing worktree lanes don't fork.
    """
    kanban = pt._place_by_heuristic("/www/app/.worktrees/t_1a2b3c")
    assert kanban is not None
    assert kanban["lane_key"] == pt._kanban_lane_id("/www/app")
    assert kanban["is_kanban"] is True

    wt = pt._place_by_heuristic("/www/app-wt-feature")
    assert wt is not None
    assert wt["lane_key"] == "/www/app-wt-feature"
    assert wt["lane_label"] == "feature"
    assert wt["is_main"] is False


def test_cwdless_session_with_repo_root_stays_in_its_explicit_project():
    """A row with an empty cwd but a persisted git_repo_root belongs to the project owning
    that root, not Home (#77591). Home keeps only rows with neither anchor, matching the
    renderer's ``isDetachedSession``."""
    project = _project("p_app", "App", ["/www/app"])
    owned = _session(None, repo_root="/www/app", branch="main")
    detached = _session(None)

    tree = pt.build_tree([project], [owned, detached], [], resolve=lambda _cwd: None, hydrate=True)

    explicit = next(p for p in tree["projects"] if p["id"] == "p_app")
    assert owned["id"] in explicit["sessionIds"]
    assert owned["id"] in [s["id"] for s in _sessions_of(explicit)]
    assert _home_session_ids(tree) == [detached["id"]]


def test_explicit_project_id_owns_pathless_sessions_and_beats_folder_inference():
    """Explicit ``sessions.project_id`` claims pathless sessions (cwd=None) and overrides folder matching."""
    bundles = _project("p_bundles", "Bundles", [])
    repo_proj = _project("p_repo", "Repo", ["/www/repo"])
    resolve = _resolver({"/www/repo": ("/www/repo", "/www/repo")})

    pathless_chat = {**_session(None), "project_id": "p_bundles"}
    reassigned_repo_chat = {**_session("/www/repo", branch="main"), "project_id": "p_bundles"}
    inferred_repo_chat = {**_session("/www/repo", branch="main"), "project_id": None}

    tree = pt.build_tree(
        [bundles, repo_proj],
        [pathless_chat, reassigned_repo_chat, inferred_repo_chat],
        [],
        resolve,
        hydrate=True,
    )

    bundles_node = next(p for p in tree["projects"] if p["id"] == "p_bundles")
    repo_node = next(p for p in tree["projects"] if p["id"] == "p_repo")
    assert set(bundles_node["sessionIds"]) == {pathless_chat["id"], reassigned_repo_chat["id"]}
    # Pathless sessions must survive hydration in _build_repos(include_unplaced=True).
    assert set(s["id"] for s in _sessions_of(bundles_node)) == {pathless_chat["id"], reassigned_repo_chat["id"]}
    assert bundles_node["sessionCount"] == 2
    assert repo_node["sessionIds"] == [inferred_repo_chat["id"]]
    assert _home_session_ids(tree) == []


def test_detached_project_id_bypasses_folder_and_auto_buckets():
    """Explicit ``project_id == ""`` pins the session loose in Home, bypassing both _FolderIndex and _auto_buckets."""
    repo_proj = _project("p_repo", "Repo", ["/www/repo"])
    resolve = _resolver({
        "/www/repo": ("/www/repo", "/www/repo"),
        "/www/other": ("/www/other", "/www/other"),
    })

    detached_explicit = {**_session("/www/repo", branch="main"), "project_id": ""}
    detached_auto = {**_session("/www/other", branch="main"), "project_id": ""}
    normal_auto = {**_session("/www/other", branch="main"), "project_id": None}

    tree = pt.build_tree([repo_proj], [detached_explicit, detached_auto, normal_auto], [], resolve, hydrate=True)

    repo_node = next(p for p in tree["projects"] if p["id"] == "p_repo")
    auto_node = next(p for p in tree["projects"] if p["id"] == "/www/other" and p["isAuto"])
    assert repo_node["sessionIds"] == []
    assert auto_node["sessionIds"] == [normal_auto["id"]]
    assert set(_home_session_ids(tree)) == {detached_explicit["id"], detached_auto["id"]}


def test_archived_unarchived_and_deleted_project_id_fallback():
    """An explicit ``project_id`` pointing to an archived or deleted project falls back to active folder
    inference (then auto, then Home), and unarchiving restores explicit ownership seamlessly."""
    bundles = _project("p_bundles", "Bundles", [])
    repo_proj = _project("p_repo", "Repo", ["/www/repo"])
    resolve = _resolver({"/www/repo": ("/www/repo", "/www/repo")})

    repo_filed_in_bundles = {**_session("/www/repo", branch="main"), "project_id": "p_bundles"}
    cwdless_filed_in_bundles = {**_session(None), "project_id": "p_bundles"}
    sessions = [repo_filed_in_bundles, cwdless_filed_in_bundles]

    # 1. Active: both belong to Bundles.
    tree_active = pt.build_tree([bundles, repo_proj], sessions, [], resolve, hydrate=True)
    assert set(next(p for p in tree_active["projects"] if p["id"] == "p_bundles")["sessionIds"]) == {
        repo_filed_in_bundles["id"],
        cwdless_filed_in_bundles["id"],
    }

    # 2. Archived: repo session falls back to active Repo folder; cwdless session falls back to Home.
    bundles_archived = {**bundles, "archived": True}
    tree_archived = pt.build_tree([bundles_archived, repo_proj], sessions, [], resolve, hydrate=True)
    assert not any(p["id"] == "p_bundles" for p in tree_archived["projects"])
    assert next(p for p in tree_archived["projects"] if p["id"] == "p_repo")["sessionIds"] == [
        repo_filed_in_bundles["id"]
    ]
    assert _home_session_ids(tree_archived) == [cwdless_filed_in_bundles["id"]]

    # 3. Unarchived: explicit project_id was retained, so both return to Bundles automatically.
    tree_restored = pt.build_tree([bundles, repo_proj], sessions, [], resolve, hydrate=True)
    assert set(next(p for p in tree_restored["projects"] if p["id"] == "p_bundles")["sessionIds"]) == {
        repo_filed_in_bundles["id"],
        cwdless_filed_in_bundles["id"],
    }

    # 4. Deleted (absent from projects list): same fallback as archived.
    tree_deleted = pt.build_tree([repo_proj], sessions, [], resolve, hydrate=True)
    assert next(p for p in tree_deleted["projects"] if p["id"] == "p_repo")["sessionIds"] == [
        repo_filed_in_bundles["id"]
    ]
    assert _home_session_ids(tree_deleted) == [cwdless_filed_in_bundles["id"]]


def _placement_mix():
    resolve = _resolver({
        "/www/app": ("/www/app", "/www/app"),
        "/www/app-feature": ("/www/app", "/www/app-feature"),
        "/repo/.worktrees/t_aaaaaaaa": ("/repo", "/repo/.worktrees/t_aaaaaaaa"),
    })
    project = _project("p_app", "App", ["/www/app"])
    # One unresolvable cwd, two persisted roots in the same project: the root decides the repo.
    multi = _project("p_multi", "Multi", ["/x/one", "/x/two"])
    sessions = []
    for i in range(3):
        sessions += [
            _session("/www/app", branch="main", last_active=1000 + i),
            _session("/www/app", branch="dev", last_active=1100 + i),
            _session("/www/app-feature", branch="feature", last_active=1200 + i),
            _session("/www/app-old-sub/deep", last_active=1300 + i),  # a deleted worktree's subdir
            _session("/home/me/notes-v2", last_active=1400 + i),  # live non-git folder
            _session("/repo/.worktrees/t_aaaaaaaa", last_active=1500 + i),
            _session(None, repo_root="/www/app", branch="main", last_active=1600 + i),
            _session(None, last_active=1700 + i),
            _session("/gone/ws", repo_root="/x/one", branch="main", last_active=1800 + i),
            _session("/gone/ws", repo_root="/x/two", branch="main", last_active=1900 + i),
        ]
    return [project, multi], sessions, resolve


def test_placement_memo_keeps_the_tree_identical(monkeypatch):
    projects, sessions, resolve = _placement_mix()
    for hydrate in (False, True):
        memoized = pt.build_tree(projects, sessions, [], resolve, hydrate=hydrate)
        with monkeypatch.context() as m:
            m.setattr(pt, "_placement_memo", lambda r: lambda session: pt._place_session(session, r))
            per_row = pt.build_tree(projects, sessions, [], resolve, hydrate=hydrate)
        assert memoized == per_row


def test_rows_sharing_a_placement_key_are_placed_once_per_pass(monkeypatch):
    projects, sessions, resolve = _placement_mix()
    probes = []
    real = pt._probe_sibling_worktree
    monkeypatch.setattr(pt, "_probe_sibling_worktree", lambda cwd, r: probes.append(cwd) or real(cwd, r))
    pt.build_tree(projects, sessions, [], resolve, hydrate=True)
    # Three rows per unresolvable cwd; the auto-bucket pass and that bucket's lane pass each
    # walk it once, instead of once per row.
    assert sorted(probes) == ["/home/me/notes-v2"] * 2 + ["/www/app-old-sub/deep"] * 2


def test_tree_reuses_cwd_lookups_only_within_one_build():
    sessions = [_session("/work/folder") for _ in range(10)]
    probes = []

    for _ in range(2):
        tree = pt.build_tree([], sessions, [], probes.append)
        assert tree["projects"][0]["sessionCount"] == len(sessions)
    assert probes == ["/work/folder", "/work/folder"]


@pytest.mark.platforms("windows")
def test_unc_aliases_keep_ids_and_distinct_repo_names_keep_separate_counts():
    def build(root):
        return pt.build_tree([], [_session(root, repo_root=root)], [], hydrate=True)["projects"][0]

    ordinary = "//host/share/Repo"
    left, right = build(ordinary), build("//?/UNC/Host/Share/Repo")
    assert left["id"] == right["id"]
    assert left["repos"][0]["groups"][0]["id"] == right["repos"][0]["groups"][0]["id"]
    rows = [_session(path, repo_root=path) for path in (ordinary, ordinary.lower())]
    projects = pt.build_tree([], rows, [], hydrate=True)["projects"]
    assert {p["id"]: p["sessionCount"] for p in projects} == {ordinary: 1, ordinary.lower(): 1}
