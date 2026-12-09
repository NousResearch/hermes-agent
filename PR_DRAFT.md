# feat(desktop): the portal sidebar's Pinned section gets its own sort

## Summary

The portal sidebar — the shell the webapp boots into — now ranks its **Pinned**
section with Pinned's own ordering key instead of the sidebar-wide Ordering, and
carries the same sort control the classic sidebar's Pinned header offers.

This builds on #138016 (@guberm), which gave the Pinned section its own sort
store and header control, but wired only the classic sidebar. A user who picked
**Updated** for Pinned saw the choice take effect in one shell and silently do
nothing in the other.

Three pieces:

1. **#138016, rebased** (2 commits, authorship unchanged): `$pinnedSortKey`,
   `PINNED_SORT_KEYS`, `sortPinnedSessions`, `PinnedSortMenu`, and the classic
   sidebar reading them. Rebased onto today's `main`; the rebase needed three
   conflict resolutions and they live in one clearly-labelled merge commit so the
   original commits stay verbatim.
2. **Portal glue**: `portal/portal-sidebar.tsx` ranks Pinned with
   `sortPinnedSessions(pinned, $pinnedSortKey, dotStates)` and only offers the
   drop handler while the key is `manual` (dragging *is* the manual order);
   `simplified-pinned-sessions.tsx` carries `PinnedSortMenu` in the section
   header, behind the `group/section` hover scope, hidden for a single row.
3. **Tests**: portal-level regressions that render the real `PortalSidebar`, plus
   store-level coverage of `$pinnedSortKey`.

No new store code, no new strings, no new persistence key: the portal reuses
#138016's keys and control verbatim, so both shells read and write one
preference.

## Why the portal matters

The webapp is the default shell, and pinned chats are a large share of a heavy
user's sidebar. The workflow the pins exist for is an inbox — pin what
needs follow-up, sort the Pinned section by **Updated**, work from the top, unpin
when done. That workflow is exactly the one the classic-only wiring broke: in the
portal, the Pinned list ignored the sort key, so the inbox stayed in drag order
and the most recently active pinned chat was wherever it happened to be dropped.

## Lineage

* Upstream PR **#138016** — "feat(desktop): let the Pinned section be sorted" by
  **@guberm** (Michael Guber), head `1b0ae6e1c5d5669dd77aee5d9867b87b18740861`,
  closed unmerged. The two feature commits (`12a781719a`, `341897a206`) are
  carried here with their original authorship, messages and content; the
  rebase-only resolutions are isolated in one merge commit authored by me.
* Issue **#142317** — the request this closes out: Pinned cannot be sorted.
* This PR is the successor to #138016: same store, same control, plus the portal
  shell that #138016 did not reach.

Rebase conflicts (all three are drift, not disagreement):

| file | resolution |
| --- | --- |
| `store/layout.ts` | the pin-*order* storage key moved to `store/pinned-sessions.ts`; only `SIDEBAR_PINNED_SORT_STORAGE_KEY` stays beside the other sidebar keys |
| `app/chat/sidebar/index.tsx` | `main` dropped the `applySidebarNavPrefs` import; keep `main`'s import line, add `sortPinnedSessions` |
| `locales/_keys.desktop.json` | keep both new keys in sorted order |

## Test evidence

```
pnpm -C apps/desktop exec vitest run src/store/sidebar-sort.test.ts src/store/pinned-sort-key.test.ts
  Test Files  2 passed (2)
       Tests  16 passed (16)

pnpm -C apps/desktop exec vitest run src/app/chat/sidebar/simplified-agent-sidebar.test.tsx
  Test Files  1 passed (1)
       Tests  78 passed (78)      # includes 5 new portal Pinned tests

pnpm -C apps/desktop exec vitest run src/app/chat/sidebar/chat-sidebar.integration.test.tsx src/app/chat/sidebar/filter-menu.test.tsx
  Test Files  2 passed (2)
       Tests  19 passed (19)
```

The new portal tests render the real `PortalSidebar` and assert the rendered
Pinned row order: pin order while the key is `manual`, recency order when it is
`updated`, pin order again when the *sidebar-wide* Ordering is `updated` (Pinned
ignores it), the header control opening and re-ranking the list, and the control
disappearing for a single pinned row.

## Scope, honestly

* No config flag and no setting is added: Pinned's sort is a per-connection
  preference, defaulting to `manual`, exactly as #138016 defined it.
* No host access, no data migration, no server-side change. This is renderer-only.
* The `Updated` key ranks by `last_active` with `started_at` as the fallback;
  ties keep the pin order (stable sort), so an equal-ranked pair does not shuffle
  between renders.
* Classic sidebar behavior is unchanged from #138016 — the diff there is the
  rebase, not new behavior.

Happy to split the rebase commit out, or to hand the rebase back to @guberm if he
would rather reopen #138016 — feedback welcome.
