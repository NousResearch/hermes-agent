# Multi-profile repair run

**When this applies.** A repair campaign touches several Hermes profiles at
once and one artifact must land identically in every profile — a canonical
probe, a method reference — with the estate proved afterwards. The audit
semantics (matcher, classification, repair targets) live in
`archive-integrity-audit.md`; this file is the RUN mechanics: install,
repair, prove.

## 0. Fix the shape before the first write

- **One canonical artifact, N destinations.** Author it once in a scratch
  path, verify it there, then install the SAME bytes everywhere.
- **Executables are identical everywhere; method references are adapted
  per profile.** A probe's matcher is the contract — a per-profile edit
  produces a per-profile verdict. A method reference's prose may name
  profile-local owners, so adapt it deliberately and say which parts are
  profile-specific.
- **Name the owner per destination.** The skill hosting the artifact may
  differ between profiles (`hermes-agent` in some, `hermes-agent-skill-authoring`
  in others). Record the destination path per profile before writing; a
  path assumed for one profile is a wrong path in the next.
- **Two live `SKILL.md` files answering to ONE name is a loader ambiguity.**
  The loader refuses to guess between same-tier copies that carry the same
  `name:`, so the skill becomes unloadable BY BARE NAME — and identical copies
  can drift into that state the moment one of them is edited. When the user
  asks for consolidation, MERGE rather than pick: port the unique content of
  the copy being removed into the SURVIVOR, then delete the stale one. Keep
  the categorised original (a top-level duplicate beside a categorised skill
  is the usual shape), back up both, and prove the result with
  `skill_view("<name>")` — a file count does not prove the loader can resolve
  the name.

## 1. Install, then verify by digest

```bash
# author once, in a scratch path
sha256sum /staging/probe.py
# install per destination
install -m 755 /staging/probe.py "$dest/scripts/probe-archived-skill-references.py"
# verify per destination
sha256sum "$dest"/scripts/probe-archived-skill-references.py
```

A copy that lands with a different digest than the staging file is a
half-written or pre-existing file, not a successful install. Compare
digests per destination and report the set — "installed in four profiles"
is true only when four digests match the canonical one.

## 2. Guarded replacements match the bytes on disk

Build each replacement from the EXACT bytes read from the target file. A
guarded replacement whose expected old string is a re-indented or
re-wrapped reconstruction silently SKIPS the row it does not match: the
assertion fires, the row is skipped, and the batch reports fewer applied
edits than rows planned. Count applied rows against planned rows and treat
a skipped row as UNAPPLIED, never as "already correct".

Make the batch idempotent — skip a replacement whose new text is already
present — and separate the mutation phase from the reporting phase. A
batch that raises inside its summary loop has already written every
earlier edit, so verify by re-reading the FILES rather than by trusting
the run's own count.

## 3. A file that changes under you is a concurrent writer

Another session can be editing the same tree while you work. The symptom
is a digest or size that differs between your write and your later
verification, for a file you did not touch again.

- Do NOT overwrite the file with your version. The other writer may hold
  the CORRECTED version — a fixed default scope, a corrected rule — and
  restoring yours discards that fix.
- DIFF the two versions, read both, and adopt the better one.
- Then re-verify the digest across every destination, because the
  reconciliation may itself need propagating.

Convergence is the goal: one canonical artifact with ONE digest in every
profile, not "the version this session wrote".

## 4. Long scans belong in the background

A full-estate sweep takes minutes. A foreground tool cell has a hard
timeout that kills the session kernel and loses its state — including the
results the sweep was producing.

- Run the slow scan as a background process that writes its output to a
  file, then read the file.
- Split the run: fast structural checks inline, the slow scan detached.
- If a foreground run dies on timeout, the scan did not report zero — it
  reported NOTHING. Re-run it detached; never carry a partial run forward
  as a result.

## 4b. Renaming an archived skill is a TWO-IDENTITY change

`restore_skill()` resolves an archived package by DIRECTORY NAME first and by
frontmatter `name:` second, so renaming only one of the two leaves the old
identity live and the collision untouched. Change BOTH: the directory and the
frontmatter `name:` line.

- **Why both.** A directory-only rename still matches the old frontmatter via
  the fallback branch; a frontmatter-only rename still matches the old
  directory via the exact-name branch. Either half alone leaves the restore
  collision in place.
- **The new name must be free in TWO spaces.** As a declared skill name
  anywhere in the tree, and as a directory name. Check both, and check the
  profile's own `skills/` layout: a restore destination is `<skills>/<name>`,
  so a name that already exists as a CATEGORY directory (e.g. `skills/github`
  holding `github-issue-to-pr`) is still a blocked destination.
- **Do the bookkeeping with the supported APIs, in the profile's own context.**
  The curator ledger entry goes through `skill_ledger.record_mutation()` (never
  by hand-editing `.curator_ledger.jsonl`), and the usage sidecar through
  `skill_usage.load_usage()` / `save_usage()`. Each profile needs ITS OWN
  `HERMES_HOME` so the APIs resolve that profile's ledger and sidecar — set it
  per profile and assert the resolved paths before mutating.
- **Capture the before-state first.** `skill_ledger.capture_before()` stores
  the blobs that make the change reversible; verify every blob is readable
  before you rename anything.
- **Prove reversibility, don't assume it.** `rollback_entry()` refuses paths
  outside the active skills root, so exercise it in a throwaway copy of the
  home with the copied ledger's paths rewritten into the sandbox — the real
  estate is never touched.
- **Check what else keys on the old name.** A sync manifest keeps a dropped
  built-in's entry alive only while the name appears among ACTIVE frontmatter
  names or archive DIRECTORY names; renaming an archive dir can silently
  orphan that provenance. Also check `.curator_suppressed`, which lists
  built-in names, not paths.
- **Restore refusal messages must be read, not pattern-matched.** With
  `curator.prune_builtins` ON, restoring a bundled name is refused for
  shadowing; with it OFF (or absent from the config copied into a sandbox)
  the same call can fail for a completely different reason. A simulation that
  omits `config.yaml` reports refusals the real estate would not produce.

## 4c. Who owns the usage record? Check before re-keying it

Renaming an archived package usually means the OLD name has a usage record that
belongs to the ARCHIVED copy — `state: archived`, `created_by: null`, no live
telemetry — and re-keying it to the new name is correct. But that is not always
the case.

- **Read the old name's usage record FIRST and classify it.** A record with
  `state: active`, a non-zero `use_count`/`view_count`/`patch_count`, and
  `archived_at: null` describes the LIVE skill, even though the archived copy
  shares the name. Re-keying it would strip the live skill of its history AND
  hand the archived copy the live skill's telemetry.
- **Same-lineage case: leave the live record alone and mint a fresh archived
  record.** Keep the live skill's record under the OLD name, byte-for-byte, and
  create a NEW record under the archived name with `state: archived`,
  zeroed counters, `pinned: false`, and `archived_at` taken from the archived
  DIRECTORY's own mtime — the true archive stamp. An archived package with no
  record at all is also normal; several archived packages legitimately have
  none.
- **Preserve the archived directory's mtime across the rename.** The curator
  ages an archive for purge from `max(archived_at, dir mtime)`; a rename that
  perturbs the mtime shifts the purge clock. A plain directory rename
  preserves it — assert it did.
- **Do not create a false archived record from the live one's history.** The
  archived copy's counters must be zero; its `archived_at` must reflect when it
  was archived, not when the live skill was last used.

## 5. Prove the estate, and label every count

- **A live-skill count over unique NAMES hides duplicates.** Two
  `SKILL.md` files can carry the same `name:`; the loader indexes both, so
  a name-based count reports one skill where the tree holds two files.
  Count files and names separately and report the gap.
- **A zero candidate count is meaningful only with its scope.** The run
  must cover BOTH the archive-only class and the absent-from-live class; a
  scope covering one reports zero over a profile whose defects are all in
  the other. Quote the scope beside the count.
- **An archive that stayed byte-identical is a result.** Compare against
  the pre-repair hash baseline, per profile.
- **Unchanged means unchanged.** Hash the trees you did not repair and show
  they are unchanged.
- **The loader-readiness check takes a PROFILE and a skills-ROOT-RELATIVE
  PATH, and a package the profile does not hold ABORTS the run.** `--profile
  <name>` names the profile and `--skill <path>` names the package by its path
  relative to that profile's `skills/` root — not by its bare `name:`.
  Passing a package the profile does not hold makes the checker stop with a
  non-zero exit and NO verdict line, which reads like a failure of the repair
  you just made. Split the sweep per profile over the packages that profile
  actually holds, and read a run that printed no VERDICT as an INVOCATION
  error, not as a defect in the estate.

## 6. Record the mutation: assert the manifest, because the ledger drops it

The curator ledger stores a per-file manifest (`path` + `sha256`) for the
before and after states. Two properties of that manifest are YOUR
responsibility, because the ledger's own delta pass enforces neither and
reports neither.

- **The paths are a SET, not a list.** One script that touches a package in
  two stages — a frontmatter edit and a prose edit in the same file, or a
  file that is first installed and then propagated — notes that file twice,
  and the entry carries the path twice. A rollback replays the manifest in
  order and writes the same file twice, and the entry reads as two edits
  where there was one. Deduplicate by path while building the manifest.
- **Assert "every path actually changed" on the manifest you PASS, not on the
  stored entry.** The append helper computes a delta and DROPS any path whose
  hash is identical on both sides, so a file you noted without changing
  vanishes from the record instead of being flagged — and a path-set equality
  check on the stored entry still passes, because the dropped path is absent
  from both sides. Assert both properties on the manifest before appending,
  or the entry silently under-reports what changed.

Append one entry per mutated profile, each carrying that profile's own
paths, and read the returned id back.

**A ledger entry's `before` hash must be the bytes that were ACTUALLY on disk
immediately before THAT mutation — and the authoritative record of those bytes
is the PREVIOUS entry's `after`, not the backup you took first.** A backup
taken before an EARLIER repair holds the state as of that repair, so using it
as the `before` of a LATER one records a hash for a state that never existed
in this profile's history. When a second change lands on a file an earlier
entry already touched, take the `before` from the earlier entry's `after`
manifest, and take it from the BACKUP only for paths the ledger has not
seen. Verify the two agree before writing: if the backup and the prior
entry's `after` disagree for the same path, a background writer changed the
file between them, and the prior entry's `after` is the correct `before`.

**A background writer's divergence makes each profile's entry legitimately
record a DIFFERENT file set — do not force them to match.** When one
profile's copy was amended by a curator between two edits, the second edit
changed a different set of files in that profile than in its siblings, so
its entry carries fewer paths. The entries are correct as they are; assert
per entry that its paths are a set and its hashes all changed, not that the
profiles' entries list the same files.

**When a ledger entry's `before` was recorded wrong, CORRECT THE ENTRY rather
than appending a second one.** An entry whose `before` names a stale hash
misdescribes the mutation it records, and a second entry for the same change
leaves both in the ledger. Rewrite the `before` manifest in place, keep the
entry id, and note the correction in the entry's evidence so the correction
is itself auditable.

## Pitfalls

- **A verification harness that silently tests the wrong tree is a false
  PASS.** Two traps produce one:
  - `runpy.run_path()` returns a COPY of the module globals, so patching a
    constant on the returned dict never reaches the module. Use
    `importlib` to load the module as an object, or the harness quietly
    exercises the REAL estate instead of the sandbox copy — every check
    "passes" while proving nothing.
  - The Hermes payload modules resolve `HERMES_HOME` at IMPORT time, so
    switching profiles mid-run needs the `tools.*` modules purged from
    `sys.modules` and re-imported, not just a changed environment
    variable. Assert the resolved ledger/skills/usage paths per profile
    before mutating.
  Print the paths the harness actually used, and compare them against the
  intended target before trusting a green run.
- **Copy the tree wholesale when the test's point is a file class you
  might filter.** A sandbox that excludes `__pycache__` never exercises
  the transient-file path at all.
- **A harness that builds temp homes must delete the mkdtemp ROOT — and
  `mkdtemp` dirs are NOT pruned by Hermes.** `tempfile.mkdtemp()` writes
  to the OS temp dir (`/var/folders/.../T`), while the Hermes scratch
  pruner only covers `~/.hermes/**/cache/scratch`. A leaked temp home is
  therefore permanent until a human deletes it. Removing `home.parent`
  (the `tmp/profiles/` level) leaves `tmp/` and every home under it on
  disk, because the unit of cleanup is the mkdtemp ROOT, not the profile
  dir inside it. Keep the root in a registry and remove it:
  `roots[home] = tmp` … `shutil.rmtree(roots.pop(home))`. `Path` objects
  have `__slots__`, so the root cannot be stashed as an attribute on the
  path — use a dict. MEASURE it: count dirs matching your prefix before
  and after the run and assert the delta is zero. A harness that creates
  three homes per iteration and tears down one leaks two per iteration,
  and across a campaign that is GiB-scale — this exact bug left 95 dirs,
  61k files, and 3.47 GiB behind, invisible from the scratch dir.
- **A baseline key format is part of the contract.** A hash baseline written
  as `{profile}|.archive/<rel>` does not compare against a tree walked as
  `<rel>` relative to `.archive/` — every file reads as appeared AND
  vanished. Read the baseline's key shape before writing the comparator, or
  a real mismatch reads as a mass change.
- **Distinguish "moved" from "appeared".** A renamed package's new paths are
  neither new files nor vanished ones; the comparator must map old path ->
  new path and assert the CONTENT is identical, or a deliberate rename is
  scored as a total rewrite.
- **A rename is not "content identical".** The `name:` line changes by
  design. Verify byte-identity against the ledger's own captured pre-mutation
  blobs and assert that the ONLY differing line is the `name:` line — that
  separates the intended change from an unintended one.
- **The ledger's `before` paths are PRE-rename.** A comparator that reads a
  before-manifest and looks for those paths on disk after the rename will
  raise FileNotFoundError; map them through the rename first.
- **An aborted batch is a HALF-APPLIED tree, not a no-op.** Every edit
  before the abort is already on disk; re-run idempotently and verify the
  files themselves.
- **A killed foreground scan is an UNKNOWN, not a clean tree.** A run that
  died on timeout produced no verdict at all.
- **A unique-name count is not a file count.** Report both, or a duplicate
  set reads as a drift in the count.
- **A digest mismatch after install means CONCURRENT EDITING, not a broken
  copy.** Diff before overwriting, or you restore your own version over a
  fix someone else made.
- **Report per-destination digests, not a single "installed" claim.** The
  estate is only canonical when every copy matches.
- **A refusal from a sandbox is only as faithful as the sandbox.** Copy the
  profile's `config.yaml` into the temp home, or config-driven gates
  (`prune_builtins`) silently take their default and the test proves the
  wrong thing.
- **A loader's index can exceed the tree.** Shared external skill roots
  (e.g. `~/.agents/skills`, `~/.claude/skills`) are indexed alongside a
  profile's own tree; reconcile index size against a raw filesystem walk
  before reporting a live-skill count as a profile's.
- **Move the evidence OUT of the scratch before pruning the scratch.** A
  repair's inventory — the raw finding list, the before/after census, the
  applied script — is what lets a later session re-derive the decision, and
  the scratch is a workbench that gets pruned on a timer. Move that evidence
  beside the backup, and prune only the transient artefacts (probes, staging
  copies, per-run JSON), keeping the functional baselines a rollback still
  needs. Pruning the scratch and the evidence together destroys the record
  of what was decided and why.
