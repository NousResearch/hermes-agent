# Archive restore collisions

An ARCHIVE RESTORE COLLISION exists when the identity a live install needs is
already owned by a DORMANT ARCHIVED copy. The loader indexes live `SKILL.md`
files by frontmatter `name:`; an archived copy keeps its original `name:` and
keeps answering that name in any scan that walks the whole tree — so a
profile that already archived a skill under the name you are about to install
holds two candidates for one identity.

Restoring a skill from the archive is therefore not a copy: it is a RENAME of
the archived artifact, plus a live install, in that order.

## Classify before touching anything

A target profile may hold:

| State | Action |
|---|---|
| a live copy of the SAME generation | nothing to restore; verify bytes only |
| a live copy of a DIFFERENT generation | merge (see `cross-profile-skill-sync.md`) |
| NO live copy, but a dormant ARCHIVED copy whose `name:` is the identity needed | restore: live install + archive rename |
| no copy at all | fresh install; no rename |

Only the third case needs the rename. Detect it by scanning the profile's
`.archive/` tree for a `SKILL.md` whose frontmatter `name:` equals the
identity you are about to install — and by checking that the name is not
already live, because the live copy plus the archived copy is the collision.

## The rename changes TWO things, together

Renaming only the directory leaves the archived `SKILL.md` still declaring the
old `name:`, and the identity is still claimed — the directory name and the
frontmatter name are separate surfaces and both must move.

- the ARCHIVE DIRECTORY path (its name becomes the archived identity, e.g.
  `<name>-archived`), and
- the ARCHIVED `SKILL.md`'s frontmatter `name:` line (same new value).

Leave the archived `SKILL.md` BODY byte-identical. The archived copy is the
historical record of what that profile once held; a rename that also
reformats, re-wraps or re-writes it destroys evidence and invalidates every
prior comparison against it.

Assert the edit afterwards: exactly ONE line of the archived `SKILL.md`
differs, and it is the `name:` line. Diff the whole renamed directory
against a pre-rename backup to prove the rest survived.

## Install the LIVE copy FIRST, then rename

The order is not stylistic.

- The live install must exist before the archive gives up the name — the
  other way round leaves a window in which the identity is unowned.
- The sanctioned rename tool refuses to act while the old identity is still
  live, because it would create the collision it exists to remove.
- Renaming first also re-keys the USAGE RECORD from the old name to the new
  one while the live skill still owns the old name, leaving the live skill
  with no usage record and no install provenance. Renaming second leaves the
  live skill clean and the archived copy carrying its own record.

So: install live → verify the live copy loads → rename the archive → verify
the archived copy still carries its own name and the live one still owns the
original.

## Use the sanctioned tool, and record the mutation

Do not hand-edit the archive. The supported path takes the archive backup
itself, refuses to overwrite an existing backup path, and appends a ledger
entry recording the rename. Run it in dry-run mode first to see the exact
planned change, then for real, then read back the ledger entry to confirm the
mutation was recorded — an unrecorded archive rename leaves the next session
unable to tell an intentional rename from a stray edit.

If the tool refuses because a backup path already exists, move that backup
aside rather than deleting it: it is the only copy of the pre-rename bytes.

## Consequences to check afterwards

- **The old name is now unloadable-by-name only via the live copy.** Any
  prose pointer elsewhere that named the archived skill still resolves to the
  live install of the same name — which is usually what the author meant, but
  it is worth confirming the pointer's intent matches.
- **Re-run the archive-reference probe AFTER the rename.** Installing a
  merged package into a profile that lacked a sibling it pointed at is the
  moment dead pointers become live; the rename changes which copy a pointer
  resolves to, so the probe must run on the post-rename tree.
- **Re-check name collisions across the whole profile.** Renaming frees one
  identity and consumes another; the new archived name must not collide with
  an existing live or archived skill.

## Verification

- [ ] The live skill loads by its original name in the target profile
      (`skill_view("<name>")` resolves, not just a file listing).
- [ ] The archived copy sits under a NEW directory whose name differs from
      the live identity.
- [ ] The archived `SKILL.md` frontmatter `name:` matches its new directory,
      and differs from the live identity.
- [ ] The archived `SKILL.md` differs from its pre-rename backup on EXACTLY
      ONE line — the `name:` line.
- [ ] The ledger records the rename.
- [ ] A whole-profile collision scan reports no remaining duplicate names and
      no live/archived pair claiming one identity.
