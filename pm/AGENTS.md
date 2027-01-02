# pm/ — dependencies and Hermes environments

Applies on top of the root `AGENTS.md` (which carries the short form of the pinning rule).

## Dependency pinning policy

Direct dependencies in `pyproject.toml` are exact pins (`==X.Y.Z`); do not add a range without a
written justification. A justified range carries an upper bound: `>=floor,<next_major`
(`"urllib3>=2.8.0,<3"`); pre-1.0: `<0.(minor+2)` (`>=0.29,<0.32`). Git URLs: 40-char commit SHA. GitHub Actions: SHA + `# vN` comment. CI-only
Python requirements: `==exact`. A bare `>=X.Y.Z` is rejected by CI and reviewers.
After changing `pyproject.toml`, run `hermes pm lock`, re-source `./activate`, and commit
`pyproject.toml` with `uv.lock`.

PM owns Hermes Python dependency changes. Use `pm.sync_venv(['extra'], explicit=True)`
for declared runtime extras, `hermes pm install` for setup/sync, and `hermes pm repair`
for damaged dependencies. Do not mutate Hermes environments with raw pip or uv.
Developer-only tools (`just`) are optional packages in `pm.testenv.DEVELOPER_TOOLS`: the
`--test-environment` install provisions those the lockfile pins; a user install or desktop bundle
never does.
Use `pm.build_environment` for fresh build outputs and `pm.ensure_environment` for
isolated tool environments. Callers receive an interpreter or tool path, not uv.
Nix's declarative uv2nix builds and unrelated user projects remain independently owned.

The `[tool.uv] exclude-newer = "3 days"` release-age check covers **Hermes's own dependencies
only**, exact pins included, with one per-package exemption class: CA trust stores (`certifi`),
whose revocation releases must reach the lock the day they ship (`exclude-newer-package`; nothing
else goes there). It runs when Hermes LOCKS
(`hermes pm lock`, CI's lock check), never on users' machines: every generated workspace drops the
cutoff (`pm/workspace.py::_without_release_age`), so a mirror without upload times cannot break an
install (#135589). Plugin resolution is unchanged by this: core's exact pins stay put, and a plugin
may move a transitive core package within core's declared ranges
(`tests/pm/test_workspace_build_inputs.py::test_plugin_can_move_compatible_transitive_but_not_exact_requirement`).
Plugin `python_dependencies` follow the plugin's own policy, not this release-age rule.
JS: `minimumReleaseAge` (14 days) in `pnpm-workspace.yaml`; an exemption is one exact
`- name@1.2.3  # why` line in `minimumReleaseAgeExclude`, which `hermes pm update --pnpm` names
and later drops (`apps/docs/content/en/reference/package-management.md` § Release age and package mirrors).
