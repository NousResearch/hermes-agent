import type { Unstable_TriggerAdapter, Unstable_TriggerItem } from '@assistant-ui/core'
import { useStore } from '@nanostores/react'
import { useCallback } from 'react'

import { refChipLabel } from '@/components/assistant-ui/directive-text'
import { useContributions } from '@/contrib/react/use-contributions'
import type { HermesGateway } from '@/hermes'
import { cachedPathCompletion, hasCachedPathCompletion } from '@/lib/slash-completion-cache'
import { normalize } from '@/lib/text'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { resolveNewChatOwnerRoute } from '@/store/profile'
import { $projectScope } from '@/store/project-scope'
import { $currentCwdExplicit, $newChatWorkspaceTarget } from '@/store/session'

import { useSessionView } from '../../session-view'
import type { ComposerAtCompletionSource } from '../contrib'
import { COMPOSER_AREAS } from '../contrib'

import { completionOwner, completionOwnerKey, requestCompletion } from './completion-route'
import { draftPathKey, draftPathTarget, requestDraftPaths } from './draft-path-target'
import { sessionMentionEntries } from './session-mention-entries'
import type { CompletionEntry, CompletionPayload } from './use-live-completion-adapter'
import { useLiveCompletionAdapter } from './use-live-completion-adapter'

const KIND_RE = /^@(file|folder|url|image|tool|git|session):(.*)$/
const REF_STARTERS = new Set(['file', 'folder', 'url', 'image', 'tool', 'git', 'session'])
// Answered client-side from the session list + search, never by the gateway's path listing.
const SESSION_QUERY_RE = /^session:(.*)$/
// These bare tokens are context actions, not profile handles.
const SIMPLE_CONTEXT_REFS = new Set(['@diff', '@staged'])

const STARTER_META: Record<string, string> = {
  file: 'Attach a file reference',
  folder: 'Attach a folder reference',
  url: 'Attach a URL reference',
  image: 'Attach an image reference',
  tool: 'Attach a tool reference',
  git: 'Attach git context',
  session: 'Reference another chat'
}

function starterEntries(query: string): CompletionEntry[] {
  const q = normalize(query)
  const kinds = Array.from(REF_STARTERS)
  const filtered = q ? kinds.filter(kind => kind.startsWith(q)) : kinds

  return filtered.map(kind => ({
    text: `@${kind}:`,
    display: `@${kind}:`,
    meta: STARTER_META[kind] || ''
  }))
}

function mergeCompletionEntries(
  preferred: CompletionEntry[],
  fallback: CompletionEntry[],
  claimedHandles?: Set<string>
): CompletionEntry[] {
  const seenHandles = new Set<string>()

  return [...preferred, ...fallback].filter(entry => {
    const key = normalize(entry.text)

    if (!/^@[^:\s]+$/.test(key) || SIMPLE_CONTEXT_REFS.has(key)) {
      return true
    }

    // A contributed row claimed this handle as another label for a target it
    // already lists (a bot's raw profile name under its title slug). The
    // gateway's own row for that name is the same routable identity offered
    // a second time — keep the contributed row, drop this one.
    if (claimedHandles?.has(key)) {
      return false
    }

    if (seenHandles.has(key)) {
      return false
    }

    seenHandles.add(key)

    return true
  })
}

interface AtItemMetadata extends Record<string, string> {
  icon: string
  display: string
  meta: string
  /** Raw `text` field from the gateway, e.g. `@file:src/main.tsx` or `@diff`. */
  rawText: string
  /** Just the value portion (after `@kind:`), or empty for simple refs. */
  insertId: string
}

function textValue(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback
}

/** Parse the gateway's `text` field (`@file:src/foo.ts`, `@diff`, `@folder:`) into popover-ready data. */
function classify(entry: CompletionEntry): {
  type: string
  insertId: string
  display: string
  meta: string
} {
  const match = KIND_RE.exec(entry.text)

  if (match) {
    const [, kind, rest] = match

    return {
      type: kind,
      insertId: rest,
      // The row shows exactly what picking it produces. Upstream keeps one
      // label per item and hands it to the chip verbatim (DirectiveNode's
      // `__label = item.label`); our wire format is `@kind:value`, which can't
      // carry a label the way their `:type[label]{name=id}` does, so the same
      // invariant is held by deriving both ends from refChipLabel. Without
      // this the list said `desktop/`, the editor said `apps/desktop/`, and
      // the chip said `desktop` — three names for one folder.
      display: rest
        ? kind === 'session'
          ? textValue(entry.display) || refChipLabel(kind, rest)
          : refChipLabel(kind, rest)
        : textValue(entry.display, `@${kind}:`),
      meta: textValue(entry.meta)
    }
  }

  return {
    type: 'simple',
    insertId: entry.text,
    display: textValue(entry.display, entry.text),
    meta: textValue(entry.meta)
  }
}

/** Live `@` completions backed by the gateway's `complete.path` RPC, with
 *  contributed sources (composer.atCompletions — e.g. Bot Mode agent handles)
 *  merged ahead of the path results. */
export function useAtCompletions(options: {
  gateway: HermesGateway | null
  sessionId: string | null
  cwd: string | null
  /** Whose chats `@session:` lists while nothing names the chat's owner (ChatBar's `profile`). */
  profile?: string | null
}): { adapter: Unstable_TriggerAdapter; loading: boolean } {
  const { gateway, sessionId, cwd, profile } = options
  const enabled = Boolean(gateway)
  const focusedOwner = useStore($focusedAgentOwner)
  // Only main's composer holds a chat with no session at all; elsewhere a missing id is a chat still loading.
  const view = useSessionView()
  const unsent = useStore(view.$storedId) === null && view.kind === 'primary' && !sessionId
  // What else moves an unsent chat's folder; `draftPathTarget` reads them again when asked.
  const folderPicked = useStore($currentCwdExplicit)
  const folderTarget = useStore($newChatWorkspaceTarget)
  const projectScope = useStore($projectScope)
  const draftEpoch = unsent ? `|${folderPicked}|${folderTarget}|${projectScope}` : ''

  // The composer outlives the chat it shows, and the same `@` means other agents in the next one.
  const epoch =
    `${focusedOwner?.connectionId ?? ''}::${focusedOwner?.profile ?? ''}|${sessionId ?? ''}|${cwd ?? ''}|${profile ?? ''}` +
    draftEpoch

  const contributed = useContributions(COMPOSER_AREAS.atCompletions)

  // Contributed rows for the query, mapped into the gateway entry shape so
  // one classify/toItem path renders every row. Provider errors are isolated:
  // a throwing source drops ITS rows, never the popover.
  const contributedEntries = useCallback(
    (query: string): { entries: CompletionEntry[]; claimedHandles: Set<string> } => {
      const out: CompletionEntry[] = []
      const claimedHandles = new Set<string>()

      for (const contribution of contributed) {
        const source = contribution.data as ComposerAtCompletionSource | undefined

        if (!source || typeof source.provide !== 'function') {
          continue
        }

        try {
          for (const item of source.provide(query) || []) {
            if (!item || typeof item.insert !== 'string' || !item.insert) {
              continue
            }

            // Handles a source declares as aliases of its own row are the
            // identity it owns: the gateway lists the same target under one
            // of them (the raw profile name), and that twin gets dropped in
            // the merge below.
            //
            // A handle that is the row's own text names no alias and claims
            // nothing. Taken at face value it deleted the row that declared
            // it, so a bot whose mention tag equals its profile name never
            // reached the popover — it was listed in the Bots pane and absent
            // from the one picker that could insert it. The roster emits such
            // a handle for every local profile, and which rows hit it depends
            // on the user's naming, so it read as "only the default bot works".
            const own = normalize(item.insert)

            for (const handle of item.handles || []) {
              const claimed = normalize(handle)

              if (claimed && claimed !== own) {
                claimedHandles.add(claimed)
              }
            }

            out.push({
              text: item.insert,
              display: item.display || item.insert,
              meta: item.meta || '',
              icon: item.icon || ''
            } as CompletionEntry)
          }
        } catch {
          /* a broken source must not take down @ completions */
        }
      }

      return { entries: out, claimedHandles }
    },
    [contributed]
  )

  // Cache key: the completion depends on the query AND the directory it's
  // resolved against, so a cwd or session change can't serve another tree's
  // listing. The owner is part of it too: the listing comes from the session's
  // owning backend (#141583), and an ambient answer must not stand in for it.
  // An unsent chat's owner and folder are the ones its Send uses, never the `cwd` chip.
  const cacheKey = useCallback(
    (query: string) => {
      const draft = unsent ? draftPathTarget() : null

      return draft
        ? `${draftPathKey(draft)}|${query}`
        : `${completionOwnerKey(completionOwner(sessionId))}|${cwd ?? ''}|${sessionId ?? ''}|${query}`
    },
    [cwd, sessionId, unsent]
  )

  const fetcher = useCallback(
    async (query: string): Promise<CompletionPayload> => {
      const sessionQuery = SESSION_QUERY_RE.exec(query)

      if (sessionQuery) {
        const owner = unsent ? resolveNewChatOwnerRoute() : completionOwner(sessionId)

        return { items: await sessionMentionEntries(sessionQuery[1], owner ?? profile), query }
      }

      const starters = starterEntries(query)
      const { entries: extras, claimedHandles } = contributedEntries(query)

      if (!gateway) {
        return { items: mergeCompletionEntries(extras, starters, claimedHandles), query }
      }

      const word = REF_STARTERS.has(query) ? `@${query}:` : `@${query}`
      const params: Record<string, unknown> = { word }

      if (sessionId) {
        params.session_id = sessionId
      }

      if (cwd) {
        params.cwd = cwd
      }

      try {
        // De-duplicated the same way `/` completions are. Walking a path is
        // inherently repetitive — Tab into a folder, Backspace out, retype a
        // segment — and every one of those steps used to be a fresh
        // `git ls-files` + rank on the backend (~40ms of the ~50ms round trip
        // measured on this repo's 8k files).
        const draft = unsent ? draftPathTarget() : null

        const result = await cachedPathCompletion(cacheKey(query), () =>
          draft
            ? requestDraftPaths<{ items?: CompletionEntry[] }>(gateway, draft, word)
            : requestCompletion<{ items?: CompletionEntry[] }>(
                gateway,
                completionOwner(sessionId),
                'complete.path',
                params
              )
        )

        const items = result.items ?? []
        // `@session:` is answered client-side, so the gateway's starter list never carries it:
        // keep it beside a non-empty gateway answer instead of dropping it with the fallback.
        const base = items.length > 0 ? [...items, ...starters.filter(s => s.text === '@session:')] : starters

        return { items: mergeCompletionEntries(extras, base, claimedHandles), query }
      } catch {
        return { items: mergeCompletionEntries(extras, starters, claimedHandles), query }
      }
    },
    [cacheKey, contributedEntries, gateway, sessionId, cwd, unsent, profile]
  )

  const toItem = useCallback((entry: CompletionEntry, index: number): Unstable_TriggerItem => {
    const classified = classify(entry)

    const metadata: AtItemMetadata = {
      icon: classified.type,
      display: classified.display,
      meta: classified.meta,
      rawText: entry.text,
      insertId: classified.insertId
    }

    return {
      // Unique id keyed on the gateway's full `text` so two entries that share
      // a basename (e.g. multiple `index.ts`) don't collide in keyboard nav.
      id: `${entry.text}|${index}`,
      type: classified.type,
      label: classified.display,
      ...(classified.meta ? { description: classified.meta } : {}),
      metadata
    }
  }, [])

  // A query already in cache skips both the debounce and the loading state.
  // This is what makes walking a tree feel instant rather than merely fast:
  // the 60ms debounce exists to avoid a request per keystroke, and it buys
  // nothing when the answer is already in hand.
  const isCached = useCallback((query: string) => hasCachedPathCompletion(cacheKey(query)), [cacheKey])

  return useLiveCompletionAdapter({ enabled, epoch, fetcher, isCached, toItem })
}

/** Re-export `classify` for use by the formatter (insertion side). */
export { classify }
