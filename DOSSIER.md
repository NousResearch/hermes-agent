# DOSSIER — successor-PR artifact for #138016 + portal glue

Repo: local worktree, frozen base below; nothing pushed anywhere (see
"Remotes").
Branch: `feat/pinned-sort-portal`.

## Frozen base

| field | value |
| --- | --- |
| upstream | `https://github.com/NousResearch/hermes-agent.git` |
| frozen `main` SHA | `0b92776a3d96ca35871c2ef8d4808eecb1b1b8c2` |
| taken at | 2026-12-09 17:13 UTC, `git ls-remote <upstream> refs/heads/main` (card start) |
| clone | `git clone --filter=blob:none --no-checkout <upstream>`, then checkout of the frozen SHA |

`git ls-remote` at card start also reported
`refs/pull/138016/head = 1b0ae6e1c5d5669dd77aee5d9867b87b18740861`, matching the
card's fixed fact.

## Provenance chain

`git log --format='%h | A:%an <%ae> | %s' 0b92776a..HEAD` (real output):

```
7b28d4aa61 | A:Xavier Sudre <285329547+xaviersudre@users.noreply.github.com> | test(desktop): cover the portal Pinned section's own sort key
161dccf3f7 | A:Xavier Sudre <285329547+xaviersudre@users.noreply.github.com> | feat(desktop): portal Pinned section honours Pinned's own sort key
f2ac70b018 | A:Xavier Sudre <285329547+xaviersudre@users.noreply.github.com> | rebase #138016 onto current main: conflict resolution only
1b0ae6e1c5 | A:Michael Guber <guberm@gmail.com> | Merge remote-tracking branch 'refs/remotes/upstream/main' into pr/pinned-chat-sort
341897a206 | A:Michael Guber <577099+guberm@users.noreply.github.com> | feat(desktop): offer Name (alphabetical) ordering for pinned chats
12a781719a | A:Michael Guber <577099+guberm@users.noreply.github.com> | feat(desktop): let the Pinned section be sorted
```

| commit | author | derivation |
| --- | --- | --- |
| `12a781719a` | Michael Guber (guberm) | original #138016 commit 1, verbatim (fetch of `refs/pull/138016/head`) |
| `341897a206` | Michael Guber (guberm) | original #138016 commit 2, verbatim |
| `1b0ae6e1c5` | Michael Guber (guberm) | #138016's own merge of upstream `main` (base `24b148198e`) |
| `f2ac70b018` | Xavier Sudre | OUR merge commit: the three rebase conflict resolutions only (see BLOCKED.md) |
| `161dccf3f7` | Xavier Sudre | portal glue adapted from `carries/03-pinned-sort-portal-glue.patch` |
| `7b28d4aa61` | Xavier Sudre | portal + store regression tests |

PR merge-base: `24b148198e4c1ff8b49b9b18863d093ea20b9586`
(`git merge-base main pr138016`); `main` is 8,787 commits ahead of it, which is
why the rebase needed resolutions at all.

Authorship check — every inherited commit still names guberm, and no commit of
ours claims his authorship:

```
$ git log --format='%an %ae' 0b92776a..HEAD
Xavier Sudre 285329547+xaviersudre@users.noreply.github.com
Xavier Sudre 285329547+xaviersudre@users.noreply.github.com
Xavier Sudre 285329547+xaviersudre@users.noreply.github.com
Michael Guber guberm@gmail.com
Michael Guber 577099+guberm@users.noreply.github.com
Michael Guber 577099+guberm@users.noreply.github.com
```

## Changed files vs the frozen base

`git diff --numstat 0b92776a..HEAD` (added / removed / path):

```
24   3  apps/desktop/src/app/chat/sidebar/index.tsx
84   0  apps/desktop/src/app/chat/sidebar/pinned-sort-menu.tsx
12   7  apps/desktop/src/app/chat/sidebar/portal/portal-sidebar.tsx
84   0  apps/desktop/src/app/chat/sidebar/simplified-agent-sidebar.test.tsx
13   0  apps/desktop/src/app/chat/sidebar/simplified-pinned-sessions.tsx
 1   0  apps/desktop/src/i18n/en.ts
 1   0  apps/desktop/src/i18n/overlay-gaps.json
 1   0  apps/desktop/src/i18n/ru.ts
 1   0  apps/desktop/src/i18n/types.ts
30   1  apps/desktop/src/store/layout.ts
47   0  apps/desktop/src/store/pinned-sort-key.test.ts
59   1  apps/desktop/src/store/sidebar-sort.test.ts
64   1  apps/desktop/src/store/sidebar-sort.ts
 1   0  locales/_keys.desktop.json
```

Our own contribution is four of those files: `portal/portal-sidebar.tsx`,
`simplified-pinned-sessions.tsx` (glue) and `simplified-agent-sidebar.test.tsx`,
`store/pinned-sort-key.test.ts` (tests). Everything else is #138016's content.

## Tests — commands and real results

Runner: the upstream one (`apps/desktop` vitest projects `ui` / `ui-node`), after
`pnpm install --frozen-lockfile --ignore-scripts` in this repo.

```
$ pnpm -C apps/desktop exec vitest run src/store/sidebar-sort.test.ts src/store/pinned-sort-key.test.ts
 Test Files  2 passed (2)
      Tests  16 passed (16)          # 12 inherited from #138016 + 4 new

$ pnpm -C apps/desktop exec vitest run src/app/chat/sidebar/simplified-agent-sidebar.test.tsx
 Test Files  1 passed (1)
      Tests  78 passed (78)          # includes the 5 new portal Pinned tests

$ pnpm -C apps/desktop exec vitest run src/app/chat/sidebar/chat-sidebar.integration.test.tsx src/app/chat/sidebar/filter-menu.test.tsx
 Test Files  2 passed (2)
      Tests  19 passed (19)
```

All green. The portal tests render the real `PortalSidebar` (the harness that
already lived in `simplified-agent-sidebar.test.tsx`) and assert the rendered
Pinned row order — so a portal-component render test WAS feasible and is what
shipped; no store-only fallback was needed.

## `git am -3` outcome and adaptations

The card's prescribed `git am -3` of the two #138016 commits onto the frozen
`main` **conflicted** on the first commit. Per the card the am sub-step was
stopped and the conflicting hunks are recorded in `BLOCKED.md`. No
upstream-authored commit was hand-edited: the two feature commits enter history
verbatim, and the resolution lives in our own merge commit `f2ac70b018`.

Resolutions (all drift from 8,787 commits of `main` movement):

1. `store/layout.ts` — upstream moved the pin-order storage key into
   `store/pinned-sessions.ts`, so #138016's added `SIDEBAR_PINNED_STORAGE_KEY`
   line is dropped and only `SIDEBAR_PINNED_SORT_STORAGE_KEY` is declared.
2. `app/chat/sidebar/index.tsx` — `main` no longer imports
   `applySidebarNavPrefs`; keep `main`'s import line and add `sortPinnedSessions`.
3. `locales/_keys.desktop.json` — both new keys kept, in sorted order.

### Deviations from carry 03

* Carry 03's patch does not apply verbatim (its context assumes carry 01's
  resize markup and an older portal sidebar). The glue was re-expressed as the
  same three logical edits against today's files: `$pinnedSortKey` +
  `sortPinnedSessions` import, `pinnedSortKey = useStore($pinnedSortKey)`,
  `sessions={sortPinnedSessions(pinned, pinnedSortKey, dotStates)}` with the drop
  handler gated on `pinnedSortKey === 'manual'`, and the header `action` with
  `PinnedSortMenu` inside the `group/section` hover scope.
* Carry 01 (the portal pinned resize) is deliberately NOT part of this artifact:
  it is a separate upstream PR (#163738) and the card scoped this artifact to
  #138016 + glue.
* `data-pinned-sort-portal` (carry 03's marker attribute) is kept, so the live
  carry checker's marker semantics still line up.

## Remotes

`origin` was used read-only to fetch `main` and `refs/pull/138016/head`, then
**removed**: the artifact repo ends with **zero remotes** and zero pushes.
`git remote -v` at seal time is recorded in the completion handoff.

## Known limitations

* The artifact is frozen at `0b92776a`; a newer `main` needs the same rebase
  again (the conflict set is small and documented above).
* `pnpm install` in this repo needed `--config.engine-strict=false` because the
  repo's `.npmrc` demands Node ≥ 26 and this host runs Node 22; the install is
  offline-store backed and touches nothing outside the repo.
