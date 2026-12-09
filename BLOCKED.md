# BLOCKED.md — `git am -3` of #138016 onto the frozen base

Status: **sub-step stopped as instructed**, recorded here, and completed through a
mechanism that keeps guberm's commits verbatim (see "What was done instead").

## What was attempted

```
git checkout -B feat/pinned-sort-portal 0b92776a3d96ca35871c2ef8d4808eecb1b1b8c2
git format-patch --output-directory <scratch> 24b148198e4c1ff8b49b9b18863d093ea20b9586..pr138016
# 0001-feat-desktop-let-the-Pinned-section-be-sorted.patch
# 0002-feat-desktop-offer-Name-alphabetical-ordering-for-pi.patch
git am -3 0001-...patch
```

Result (real output):

```
Applying: feat(desktop): let the Pinned section be sorted
Using index info to reconstruct a base tree...
M	apps/desktop/src/app/chat/sidebar/index.tsx
M	apps/desktop/src/store/layout.ts
Falling back to patching base and 3-way merge...
Auto-merging apps/desktop/src/app/chat/sidebar/index.tsx
CONFLICT (content): Merge conflict in apps/desktop/src/app/chat/sidebar/index.tsx
Auto-merging apps/desktop/src/store/layout.ts
CONFLICT (content): Merge conflict in apps/desktop/src/store/layout.ts
error: Failed to merge in the changes.
Patch failed at 0001 feat(desktop): let the Pinned section be sorted
```

`git am --abort` was run; the frozen base was left untouched.

## Conflicting hunks (verbatim, from the conflicted working tree)

### `apps/desktop/src/store/layout.ts`

```diff
<<<<<<< HEAD
=======
const SIDEBAR_PINNED_STORAGE_KEY = 'hermes.desktop.pinnedSessions'
const SIDEBAR_PINNED_SORT_STORAGE_KEY = 'hermes.desktop.pinnedSort'
>>>>>>> feat(desktop): let the Pinned section be sorted
```

Cause: upstream moved the pin-ORDER key out of `store/layout.ts` into
`store/pinned-sessions.ts` between the PR base (`24b148198e`) and the frozen
base, so the context line #138016 anchors to no longer exists. The sort key is
new and has no home yet.

### `apps/desktop/src/app/chat/sidebar/index.tsx`

```diff
<<<<<<< HEAD
import { SIDEBAR_NAV_PREFS_AREA } from '@/store/sidebar-nav'
import { $sidebarSessionRankIds } from '@/store/sidebar-sort'
=======
import { applySidebarNavPrefs, SIDEBAR_NAV_PREFS_AREA } from '@/store/sidebar-nav'
import { $sidebarSessionRankIds, sortPinnedSessions } from '@/store/sidebar-sort'
>>>>>>> feat(desktop): let the Pinned section be sorted
```

Cause: `applySidebarNavPrefs` was removed from `store/sidebar-nav` on `main`
after the PR base, so the import line the patch carries as context is stale.

Both are pure drift (8,787 commits on `main` since the PR's merge base), not
disagreement with #138016's design.

## What was done instead (no upstream-authored commit was edited)

`git merge --no-ff pr138016` onto the frozen base. `git` hits the same three
conflicts (plus `locales/_keys.desktop.json`, an adjacent-keys conflict), they
are resolved once, and the resolution is committed as `f2ac70b018` — **our**
commit, whose message is "rebase #138016 onto current main: conflict resolution
only". The two feature commits and guberm's own merge stay byte-identical and
keep guberm as author:

```
12a781719a  Michael Guber <577099+guberm@users.noreply.github.com>
341897a206  Michael Guber <577099+guberm@users.noreply.github.com>
1b0ae6e1c5  Michael Guber <guberm@gmail.com>
f2ac70b018  Xavier Sudre <285329547+xaviersudre@users.noreply.github.com>   (resolution only)
```

Decision needed from the orchestrator: if the successor PR must instead present a
linear history with the resolutions folded into guberm's commits, that requires
re-authoring his commits and is therefore NOT done here.

## Third conflict (introduced by the merge, not by `am`)

```diff
<<<<<<< HEAD
    "sidebar.filter.messagingChatsHidden",
=======
    "sidebar.filter.name",
>>>>>>> pr138016
```

Resolved by keeping both keys in sorted order.
