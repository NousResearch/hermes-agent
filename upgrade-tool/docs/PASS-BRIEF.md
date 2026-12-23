# Brief for pass authors and pass reviewers

This file is the common part of every delegation that writes or reviews passes. The delegation
itself names your role (AUTHOR or REVIEWER), your checkout, your scratch directory and the passes
you own. Respond in English.

## The tool

`hermes-upgrade` upgrades the on-disk data of a Hermes installation (a root home plus profile homes
under `profiles/<name>/`) through one atomic migration per consecutive pair of a chain of 33
releases, 0.20.0 to 1.0.2, in DATA order (`src/hermes_upgrade/__init__.py`: `RELEASES`; never sort
versions). A migration FROM -> TO leaves every datum as if Hermes TO had run on it until no
conversion had work left, including lazy, batched and background work. Rule of thumb: behave like
Hermes would. The tool imports nothing from Hermes; needed code is copied in the smallest unit with
a provenance comment.

A migration is a set of PASSES. A pass is what one release does to one datum in one go (one open of
one store, one load of one file), running ROUTINE VARIANTS in the order that release runs them. The
plan (`src/hermes_upgrade/passes/plan.py`, generated from `docs/catalogue/PASSES.md`) says, per
target release, which passes exist and which slots each has.

## Hard rules

- No git command that changes anything (no add, commit, checkout, stash, reset, worktree). Read
  Hermes ONLY with `git show <tag>:<path>`, `git grep <pattern> <tag> -- <paths>`, `git log`.
  Releases up to 0.21.5 have the dated tags of `_DATED_TAGS`; later ones `v<release>`.
- Never run or import Hermes. No network.
- Never open, list, read or write anything under `/home/c2h5oh/.hermes`. Your terminal's default
  TMPDIR points there: do not use it. Scratch only under the directory the delegation names; run
  pytest with `--basetemp=<scratch>/pytest`.
- Edit only the files you own. Everything else is a FINDING for your report, including errors in
  the plan, the catalogues, the guide, the framework, the harness and the engine.
- Run tools from your checkout's `upgrade-tool/` with the prefix
  `UV_CACHE_DIR="$HOME/hermes-scratch/uv-cache" UV_PYTHON_DOWNLOADS=never UV_OFFLINE=1 uv run --python /usr/sbin/python3.14`.
  Pytest options: `-q -p no:cacheprovider -W error::DeprecationWarning --basetemp=<scratch>/pytest`.
- Ruff settings are in `pyproject.toml` (line length 110). Python 3.14, no deprecated APIs.

## Read first

1. `docs/ROUTINES.md` completely. It is the standard for layout, variants, bindings, transaction
   groups, machine facts, damaged input, ownership, tests and the report. Follow it literally.
2. `docs/DESIGN.md` section 1 (rules) and section 5 (step rules 1 to 9).
3. `src/hermes_upgrade/passes/api.py`, `passes/machine.py`, and the reference pass
   `passes/state_open.py` with `passes/state_open_memory.py` and two of its routine packages.
4. For each pass you own: `docs/catalogue/PASSES.md` sections 1, 2, 3, 4 and 6 for that pass;
   the catalogue entry of every routine in its sequences (the area files in `docs/catalogue/`);
   `docs/catalogue/FRESH.md` (what the release creates when the datum is absent);
   `docs/catalogue/WRITERS.md` and `src/hermes_upgrade/lib/writers` for files a release rewrites.
5. `docs/golden/README.md` (section 'Comparing one pass'), `DRIVER.md`, `VOLATILE.md`,
   `COVERAGE.md`; `tests/golden/harness.py`.
6. The tagged Hermes code of every slot. The tagged code wins over every document.

## Rulings that apply to every pass

- LITERAL RELEASE BEHAVIOUR is the default: the same statements, in the same order, under the same
  guards, in the same transactions, with the same error handling (what the release catches and
  continues past, the pass catches too; where the release raises out, the pass stops there with
  `state.stop`). No recovery the release does not perform and no conservatism it does not have,
  unless a `Damaged input (<id>)` line of the catalogue says so; every deliberate deviation is
  declared on the variant as a `Deviation` with its catalogue reference.
- UNKNOWN COLUMNS (user decision): where the release rebuilds a table from its declared columns,
  a column the release does not declare is dropped with its data, exactly as a real update drops
  it, and nothing is reported. Not a deviation, not a hold, not a notice. The original store is
  kept until `finalize`. The same holds for everything else the release's rebuild takes with the
  old table: indexes, constraints and triggers it does not declare, also one that carries a stock
  name with another definition. No heuristic decides whether a schema object 'is Hermes's'.
- WHAT A PASS MAY DO OFFLINE: first establish from the tagged callers what triggers the work.
  (a) A START of the service over the data (boot, a store open at start, a boot-time sweep): the
  pass does it, under the preconditions the release itself reads from the installation (a sweep
  that runs only after an adapter connects needs that adapter's persisted enable gate; a record of
  a past run is not that). (b) A LIVE REQUEST whose content, or whose choice of object, decides
  the result (which session is reopened, which board a dispatcher spawns on, which chat a message
  arrives in): nothing is written offline; register the no-write variants and cite the gate.
  (c) A LAZY conversion (the release brings a stored object to its new representation when
  something first touches it): EAGER (the project owner's decision, 2026-12-12: 'as if everything
  had been used once'). It is pulled into the migration for ALL eligible data when what is written
  depends on nothing but the stored data and release constants (not on a request, not on which
  object a live caller selected, not on host state observed at run time such as Git, files outside
  the installation, a network peer or a connected adapter) and is exactly the state the release's
  own conversion reaches for that object when it runs NOW. THE MIGRATION IS THE USE (the project
  owner, 2026-12-12: 'everything is to happen at migration time'; 'do the same thing a Hermes
  release would do, even if lazily'): the clock and fresh random ids are machine facts
  (`machine.now()`, `machine.new_uuid_hex()`, `docs/DESIGN.md` section 5 rule 3) wherever the
  tagged conversion, save or constructor itself consults them, also where the clock DECIDES (a
  retention eviction, a merge by recency, an expiry the constructor applies) and not only where
  it stamps. A unit the release runs as one (a constructor's backfill with its dependent
  eviction, a save with its stamp) is done whole or not at all, never split with one half left
  for a later start. No save is made only to refresh a stamp: where the converted content equals
  the stored content nothing is written. What the tag does only on a selection or use path (the
  caller's action) stays (b), whatever clock it reads. It is NO LONGER required that the
  target treats an unconverted object the same way: name the readers that now see the converted
  form (at the target and at 1.0.2) in the module docstring. It stays (b) when the write IS the
  caller's action or choice (a reopen, a selection, an acknowledgement, a claim) rather than a new
  representation of what is stored, or when it needs a fact that is not stored. Two passes
  withdrawn earlier stay withdrawn on the first condition: inferred project roots differ from
  what Git reports; a board on disk does not prove a dispatcher swept it. A reviewer tests the
  classification before anything else.
  NOT (c), whatever the policy (the project owner's decisions, 2026-12-12): a change of file
  permissions is done exactly where a START that the pass models would do it (a), also on a store
  whose content needs no change, and never as an early side effect of a conversion; a store that
  only a live action creates (a connection, a request) is not created offline.
  WHICH STARTS COUNT for (a) (the project owner's decision, 2026-12-12): a gateway or scheduler
  start is modelled only where data stored in the installation establishes one (the launch
  premise of `docs/catalogue/gateway.md` and `cron.md`); never an assumed default-home boot.
  THE SHARED LAUNCH RESOLVER (`passes/launch.py`) answers those starts; a pass never re-derives
  them. ONE SCOPE PER STEP: resolve once with `resolve_launch_scope(homes, target,
  machine=machine)` over the COMPLETE installation (root and every profile view; anything less is
  refused, except that a `profiles/` folder whose stored mode forbids listing cannot be checked
  for completeness: the roster-dependent answers, such as a named gateway's placement, the
  supervised root slot and the Desktop fleet, then stay unknown) and reuse that scope for the step.
  Before reusing a scope after anything may have changed, call
  `scope.validate(target)`: it refuses another target and any changed recorded input (entries,
  listings, resolved locations, including a run-elsewhere folder read through another admitted
  home); unqualified queries do not check, and the scope does not fingerprint the injected clock
  or other Machine callbacks. The four module functions are conveniences for one question
  (`test_scope_rejects_wrong_target_and_changed_inputs`,
  `test_scope_fingerprints_the_resolved_marker_folder`,
  `test_marker_folder_of_another_admitted_home_is_fingerprinted`,
  `test_resolver_rejects_missing_installation_members`).
  ANSWERS: True means the service ran over this home OR over the home this one was copied from
  whole (clone-all, export/import, restored backup: nothing stored tells them apart; accepted by
  policy) (`test_owned_scheduler_evidence_survives_whole_home_copy`). False is a bare PROVED
  negative (a stored veto, a fatal startup check, or a known selector that leaves the home down),
  never a reason code, and never derived from the mere absence of a launch fact (that is None).
  None is unknown. Neither False nor None authorises a start-dependent write or replaces the
  pass's own and eager gates; a False for a named profile does not mean no gateway serves it (a
  root process may) (`test_only_s6_selector_can_veto_from_desired_stop`,
  `test_jobs_and_gateway_are_not_scheduler_proof`,
  `test_root_placement_does_not_disprove_separate_gateway`).
  EVIDENCE counts only in the shape and place the tagged producer writes it: a regular file of
  this home, not followed through links; gateway routing rows never alone (on every target); a
  delivery-obligations table alone only through 0.21.0; a recognisable local mirror always; and a
  ledger table only when it has the columns every carried tagged declaration of it has (a table
  merely carrying the name is not evidence; types, indexes and later optional columns are not
  required) (`test_salvage_obligations_table_is_not_gateway_proof`,
  `test_linked_evidence_does_not_credit_another_home`,
  `test_execution_ledger_needs_tagged_identifying_columns`,
  `test_incident_only_ledger_needs_tagged_identifying_columns`,
  `test_obligations_ledger_needs_tagged_identifying_columns`). Ticker markers follow the tagged
  text writer: the error marker is `<epoch>` LF `<diagnostic>` LF, where the diagnostic is
  trimmed at its ends only and may itself hold CR or LF characters. On a Machine whose line ending
  is CRLF the writer's translation (every LF stored as CRLF, a written CR kept) is undone exactly;
  an untranslated LF-framed marker (e.g. a home copied from a POSIX machine) stays readable there
  too. Without a Machine only the LF framing is admitted. Mixed framing, a CR before a frame LF,
  truncation and an untrimmed diagnostic are not that writer's output
  (`test_error_marker_honours_the_platform_text_line_ending`).
  STORED VETOES (tombstone from 0.21.0, no identity file from 0.21.4, run elsewhere from 0.23.4)
  beat every supplied fact (`test_stored_profile_veto_beats_gateway_launch_facts`). The
  run-elsewhere veto is read as the release reads it: the home as written
  (`<root>/profiles/<name>`) and as resolved, plus any marked name of those readings' roots that
  is the same directory (`default` = that root directory itself). A reading's marker folder is
  read through the admitted view at its root - the installation root or any admitted home, e.g.
  a profile whose own `profiles/` holds the directory another profile links to; a folder outside
  every admitted view, or one that cannot be listed, makes the answer unknown, never "no veto"
  (`test_run_elsewhere_veto_follows_written_and_resolved_home`,
  `test_run_elsewhere_marker_of_alias_vetoes_its_directory_under_any_name`,
  `test_marker_folder_of_another_admitted_home_is_read`,
  `test_unlistable_resolved_marker_folder_is_unknown`,
  `test_elsewhere_listing_requires_read_and_search`). The four answers of one home never
  contradict each other (`test_four_answers_of_one_home_agree`). Scheduler True is proof of past
  ticking over this ledger only: it does not name the process that owns the ticker, promise a
  particular sweep, or follow from the owner's premise that Desktop startup counts as a release
  start; use `scheduler_launch_home` for placement, which stays None unless the supplied, proved
  launch facts single out one process
  (`test_scheduler_launch_home_history_does_not_establish_owner`).
  LAUNCH ENVIRONMENT (the project owner's ruling LAUNCH-ENV = A, 2026-12-18): the target's
  processes start with the STOCK environment - no overrides, known empty - unless the user
  declares launch overrides (`--launch-overrides`, read per home and target through the
  Machine). The launch home's `.env` layer and the administrator's managed `.env` then apply as
  the shared environment reader layers them. The upgrader's own process environment is never a
  declaration. A `${NAME}` / `${env:NAME}` reference inside configuration whose name nothing
  declares or binds stays unknown (ruling L2-9, Q5); a direct setting nothing declares is absent
  (`test_stock_launch_environment_establishes_root_gateway`,
  `test_declared_launch_setting_decides_a_config_reference`,
  `test_declared_multiplex_override_changes_the_named_placement`,
  `test_launch_settings_are_read_for_the_home_and_target`,
  `test_upgrader_process_environment_is_not_a_launch_declaration`). A stored mode that denies
  reading or listing, or damaged input, is unknown; engine I/O failures and other SQLite errors
  propagate (`test_elsewhere_listing_requires_read_and_search`,
  `test_view_permission_error_is_fatal_with_readable_input`, `test_view_io_failure_propagates`).
  Use default `LaunchFacts` unless the coordinator supplies proved launch facts; never facts
  about the upgrader's own process.
- FURTHER DECISIONS OF THE PROJECT OWNER (2026-12-12):
  A LIBRARY THE RELEASES PIN AT TWO VERSIONS (`croniter` 6.0.0 through 0.22.5, 6.2.4 from 0.22.6):
  BOTH versions are vendored in the tool (with what the older one needs), and each target computes
  with the version it pins: exact, no job held for a version difference. (This replaces the
  earlier 'newer version only' decision: its cost, about 8 percent of ordinary schedule
  computations unknown through 0.22.5 and no guaranteed convergence, was not acceptable.)
  FACTS OUTSIDE THE HOME THAT THE TOOL CANNOT SEE (a `.env` beside the release's code, plugins
  installed into the release's own Python environment, sudo configuration of the surrounding
  environment, a default administrator directory that cannot be read): the STOCK STATE IS ASSUMED
  (none of them present) unless the user declares otherwise on the command line; every such
  assumption is a `Machine` fact with that default, never a guess inside a pass. A fact INSIDE the
  home that cannot be established stays unknown, and unknown means no write.
  DAMAGED ROWS THE RELEASE SKIPS (malformed session metadata, audit id S11): the release's own
  outcome: the damaged row is skipped and left as it is, everything else is done, the version
  stamp is published as the release publishes it, and the row is reported by name. No hold.
  A PARTIAL SWEEP THE RELEASE PERFORMS (inline images without complete correspondence to the
  retained references, audit id S21): the pass performs the ONE tagged sweep exactly as the
  release would (also where it replaces only some images) and reports the store; a later
  migration of the chain is a later sweep.
  THE UPDATER'S PRE-UPDATE SNAPSHOTS are neither created nor pruned by the tool.
  A NOTICE may substitute a stored INTEGER (a version stamp, a count), never a string. ONE EXCEPTION
  (coordinator, 2026-12-22): `gateway-lane-title` names its conversation. The API takes no string for
  it, only a `SessionId` (`passes/api.py`), rendered by `lib/rowid.py`, and refuses any other notice ID
  that asks for one. A report that names row IDs renders and orders them through `lib/rowid.py`: never
  compare or format raw SQLite values, a column holds any storage class.
  WHAT THE RELEASE ITSELF LOSES IS LOST: where the tagged conversion folds or drops stored data
  (two sign-ins of one account at 0.21.1), the pass does the same and reports the affected object
  by name.
  THE ADMINISTRATOR'S FILES outside the home (`/etc/hermes`, `$HERMES_MANAGED_DIR`) may be read,
  read-only, through `Machine.managed_input`, to decide what the release reads; nothing from them
  is copied into user data, a log or a report.
  A LAZY CONVERSION INSIDE A CALLER'S WRITE (a telemetry event that first converts an older row):
  the conversion and what depends on it are done for every stored object the tagged call could
  select; the caller's own event (today's latch, a counter) is never synthesised.
- A (b) VERDICT NEEDS THE LONG-JUMP PROOF (`docs/DESIGN.md` rule 6, 'Nothing left to Hermes may be
  lost'): work the pass does not do must still be done by Hermes later, so show with tagged lines
  that the routine still exists at EVERY later target through 1.0.2 and still accepts the oldest
  stored shape this pass leaves behind (a format, cursor or layout version that only an
  intermediate release converted is the usual trap). Where a later release dropped or narrowed
  it, say so at once: the work is then pulled in at the last release that still did it, if (c)
  holds there, or it becomes a notice the coordinator must register. A no-write pass without
  this proof is not complete.
- REMOVE AFTER CARRY: wherever a pass removes or replaces a row, block, file or list after
  carrying its content elsewhere, the report contains, per tag, the complete set of fields and
  aliases the tagged code carries, extracted from the tagged code, beside what the pass carries.
  Two data-loss defects came from a missing field in such a carry.
- LOCAL TIME: where the release turns a naive local time into an epoch (`naive.timestamp()`), use
  `machine.local_timestamp(naive)`; an explicitly configured zone is applied as the release
  applies it, with the release's own coercion of the setting's value.
- A datum at its path IS Hermes's datum: no heuristics deciding whether a file 'looks like' Hermes
  data. Levels are detection's job (`ctx.evidence`); a pass does not re-detect.
- MACHINE FACTS only through `Machine`; platform-dependent bytes only through the writers with an
  explicit `platform=`.
- CREATED FILES AND STORES: the engine stages everything private. A store or file the release
  creates WITHOUT setting a mode ends up with the process default, so the pass publishes
  `home.chmod(rel, machine.created_mode())` (`0o666 & ~machine.umask`; pass the requested bits
  when the release creates with others); one the release chmods gets that mode. The fresh
  lineages were built with umask 022. Test with an injected umask other than 022 too.
- WRITE POLICY FACTS: where the release decides how to write from its surroundings (no chmod in a
  container or in managed mode), copy its test and feed it `machine.hermes_env("HERMES_...")`
  (Hermes's own switches only, as set for the tool) and `machine.host_file(name)` (the entries of
  `machine.HOST_FILES`); a marker file inside the home is installation data. Injected machines
  have neither, so test both outcomes.
- MANAGED SCOPE: where the release's writer consults the administrator's managed scope (pinned
  YAML leaves stripped on save, pinned `.env` names not edited), read it with
  `machine.managed_file("config.yaml")` / `machine.managed_file(".env")` and apply the release's
  own parser and rule for that target; never copy, log or report a value from it. This is distinct
  from the coarse `HERMES_MANAGED` write lock, which the release tests environment-first and then
  by the home's `.managed` marker: copy that predicate per target too.
- FRAMEWORK (details in `docs/ROUTINES.md`): a pass over a component that is dated apart from
  its file names it as evidence (`Binding(evidence_key=...)` or `Member(home, key,
  evidence_key=...)`), so that a later level of the file does not veto it; a notice that
  PASSES.md section 4 assigns to your pass is exported as `NOTICES = {id: NoticePredicate(...)}`
  (a read-only predicate; the catalogue owns kind and text); `state.suppressed(error, source=...)`
  ends the slot for this run where the release catches and carries on, and is reported only if
  the slot's work is still undone at the end; `Binding(invocation=...)` keeps what the release
  keeps through one invocation (one scan instant), `Binding(save=...)` saves after each round.
- HOLDS PER TARGET: a pass module's `HOLDS` is a tuple (every target) or a dict
  `{target: (Hold, ...)}` when what the release cannot convert changes with its reader.
- A HELD HOME IS BYTE-IDENTICAL: no diagnostic copy, no partial write, even where the release
  would leave one; the hold's message names the file.
- WAITS: where the release sleeps between retries of a transient error, call
  `machine.pause(seconds)`; never `time.sleep` (the default machine does not wait).
- The pass repeats to its fixed point as repeated runs of the release would (the framework does
  this); one invocation must settle the datum and a second must be skipped.
- OWNERSHIP: a golden stage is the result of ALL passes of a release. Establish from the tagged
  code and DRIVER.md exactly which files, tables, columns and rows your pass owns; compare those
  with the TARGET stage (`assert_owned_matches`) and prove everything else identical to the SOURCE
  stage (`assert_rest_untouched`). Never just exclude.
- Reference data covers healthy inputs only. Every branch of the tagged code that the reference
  data does not exercise needs a hand-built input whose expected result you derive from the tagged
  code, never from the code under test.
- No whole-file read of a store; `home.read_prefix` for headers.
- A pass with no witness in the reference data (`pass_pairs` empty) is proven by hand-built
  inputs alone: say so in the report.
- SHARED READERS (use them; never a local substitute). A decision that the release takes from
  its configuration is read with `lib.effective_config.read_home(ctx.target, home, machine)` and
  `lookup`: the target's cold load of the user file, the administrator's scope and variable
  expansion. Test for `UNRESOLVED` and `NOT_REPRODUCIBLE` before any coercion or default: both
  mean "unknown", and unknown never authorises a write. A `.env` conversion consumes
  `lib.envfile.bindings` in order and applies the layer precedence before it decides. Paths of
  the account and the installation come from `Machine.expand_user`, `pm_store_roots` and
  `inside_install_tree`; `None` is unknown. A value from the administrator's scope, or one
  derived from it, is never copied into user data, a log or a report: its names and precedence
  may decide, nothing more.
  UNDER REPAIR (an independent review found these readers not yet safe; the names stay, the
  results will get stricter). Until this note is removed: (1) the reader returns ordinary defaults
  for a `config.yaml` that exists but does not parse, and it does not reproduce the last-good
  snapshot: check the raw file yourself; present but not a YAML mapping means the configuration
  is unknown. (2) `managed_keys` lists raw pins only: never use it to prove that a value is NOT
  administrator-derived. (3) Carry a value from a `.env` binding into user data only when the
  binding is one physical line of valid UTF-8 without a carriage return, a backslash escape or an
  inline comment, and every reference in it resolves from an earlier binding of the same file;
  anything else is unresolved. (4) `pm_store_roots` may be used to skip an executable, never to
  justify carrying one.
- SCOPED HOLD: DO NOT USE YET. `state.hold(..., blocks=...)` exists, but the review showed that a
  dependent of a blocked slot can still commit inside an atomic group and that `save` can write
  the blocked result. Use the plain hold, or keep the dependent work from running inside the
  pass, until this note is removed.

## SQLite rebuild diagnostics

When the engine refuses a SQLite rebuild, use the `VerificationError` reason, store, table and
SQLite FK ordinal (where available) to inspect the two schemas and images. The error does not print
row data. `new-foreign-key-violation` means an unmatched key has no exact before credit, exceeds its
before count, or cannot use a before occurrence because a relevant before constraint matched. Check
parent data, referenced column order and whether the copy changed storage class or value bytes.
`absent-referenced-table` is the same failure when the final parent is absent; look for inbound
references retargeted to a temporary table you dropped. `invalid-foreign-key-schema` means SQLite
rejected the schema, a finding could not be resolved, or a required lineage endpoint was missing or
invalid. `unprojectable-foreign-key` means there is a final finding, translation succeeded, but
SQLite cannot use the projected parent key in the before schema.

For renames that must carry existing orphan credit, declare one-to-one `StoreLineage(before_table,
final_table, ((before_column, final_column), ...))` using real endpoints, not temporary rename
names. An undeclared name maps to itself only when it is unclaimed. Clean renames need no
declaration. Lineage translates names only; it does not establish row identity or make changed key
values exact.

## AUTHOR: what to deliver

For each pass you own, for the targets the delegation names: the pass module, its memory module,
the routine packages, variant tests, pass tests, the golden comparison for every lineage that
contains each pair (rich and fresh), the level test on later stages, one crash-and-recover test,
and three mutations with the test that caught each. Acceptance commands: `ruff check src tests`
and `pytest tests/passes tests/routines tests/test_registry.py tests/test_independence.py` (ALL of
`tests/passes`, not only your directories: `tests/passes/test_boundaries.py` checks your modules);
`python3 docs/catalogue/gen_plan.py --check`; `python -m hermes_upgrade.passes` and
`python -m hermes_upgrade.passes --deviations`.

Report (plain text): (1) per pass and target: complete or not, golden results per lineage kind
(exact on owned / rest untouched), witnesses or none; (2) what you implemented, with the tagged
sources copied; (3) every deviation declared and why; (4) every finding on the plan, catalogues,
guide, framework, harness, engine, each with the tagged code that proves it and a proposed change;
(5) the three mutations; (6) exact output tails; (7) NOT DONE and unverified, without softening.

## REVIEWER: what to deliver

You change no source file. Compare the passes named in the delegation line by line with the tagged
code; rebuild their golden comparison with narrower ownership; build by hand the inputs the
reference data lacks (partial earlier conversions, damaged or contradictory data, absent data, big
tables where the release batches, other platforms through an injected `Machine`) and run the pass
on them; run each pass twice and on later stages; apply at least five mutations per pass in a
scratch copy and report which tests catch each; check every provenance comment you touch.

Report (plain text): findings ordered by severity (data-loss / wrong-result /
divergence-from-release / test-gap / template-risk / nit), each with WHERE (path:line and
tag:path:line), WHAT, EVIDENCE (the script you ran and its output; scripts stay in your scratch
directory and are named in the report), FIX. Then the table of release statements traced with
their status, the untested branches with their status, the mutation results, and what you did not
review. No praise and no restating of the design.
