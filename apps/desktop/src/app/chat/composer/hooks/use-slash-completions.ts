import type { Unstable_TriggerAdapter, Unstable_TriggerItem } from '@assistant-ui/core'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo } from 'react'

import type { HermesGateway } from '@/hermes'
import { translateNow, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import {
  type CommandsCatalogLike,
  desktopSkinSlashCompletions,
  desktopSlashDescription,
  type DesktopThemeCommandOption,
  filterDesktopCommandsCatalog,
  filterDesktopSubcommandCompletions,
  isDesktopSlashExtensionCommand,
  isDesktopSlashSuggestionWithOptions,
  rankSkillCommands,
  slashCompletionGroup
} from '@/lib/desktop-slash-commands'
import { $slashCompletionsEpoch, cachedSlashCompletion, hasCachedSlashCompletion } from '@/lib/slash-completion-cache'
import { normalize } from '@/lib/text'
import { onboardingChatStore } from '@/store/onboarding-session'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $setupGuideOnboarding } from '@/store/shell-policy'

import { completionOwner, completionOwnerKey, requestCompletion } from './completion-route'
import type { CompletionEntry, CompletionPayload } from './use-live-completion-adapter'
import { useLiveCompletionAdapter } from './use-live-completion-adapter'

interface SlashItemMetadata extends Record<string, string> {
  command: string
  display: string
  meta: string
  group: string
  rawText: string
  /** Completion-action id; empty for ordinary insert-a-chip completions. */
  action: string
}

function textValue(value: unknown, fallback = ''): string {
  if (typeof value === 'string') {
    return value
  }

  if (Array.isArray(value)) {
    return value
      .map(part => (Array.isArray(part) ? String(part[1] ?? '') : typeof part === 'string' ? part : ''))
      .join('')
      .trim()
  }

  return fallback
}

function commandText(value: string): string {
  return value.startsWith('/') ? value : `/${value}`
}

/** How many recent sessions to surface inline before the "Browse all…" entry. */
const SESSION_INLINE_LIMIT = 7

/** Recent chats matching a `/resume` search, then the "Browse all" row. */
function sessionCompletions(search: string): CompletionEntry[] {
  const needle = normalize(search)

  const matches = (
    needle
      ? $sessions
          .get()
          .filter(
            session =>
              sessionTitle(session).toLowerCase().includes(needle) ||
              (session.preview ?? '').toLowerCase().includes(needle) ||
              session.id.toLowerCase().includes(needle)
          )
      : $sessions.get()
  ).slice(0, SESSION_INLINE_LIMIT)

  // Nothing matches: close the menu rather than hold it open on "Browse all".
  if (needle && !matches.length) {
    return []
  }

  const items: CompletionEntry[] = matches.map(session => ({
    text: `/resume ${session.id}`,
    display: sessionTitle(session),
    meta: (session.preview ?? '').trim(),
    group: translateNow('sidebar.sessions')
  }))

  // Trailing "more" affordance (Cursor-style): picking it opens the full
  // session picker overlay directly. `text` stays a bare `/resume` so that
  // submitting it (Enter) still opens the overlay if the action is skipped.
  items.push({
    text: '/resume',
    display: translateNow('composer.browseAllSessions'),
    meta: '',
    group: translateNow('sidebar.sessions'),
    action: 'session-picker'
  })

  return items
}

export interface SlashCompletions {
  /** Null while this session offers no `/` menu: the onboarding chat before its setup ends. */
  adapter: Unstable_TriggerAdapter | null
  loading: boolean
}

/** Live `/` completions backed by the gateway's `complete.slash` RPC. */
export function useSlashCompletions(options: {
  gateway: HermesGateway | null
  /** Skill completions are per session: project-local skills follow the
   *  session's repo, so the catalog and each query are fetched and cached per
   *  session. */
  sessionId?: string | null
  /** The tile's routed profile: scopes the palette while a draft has no session yet (#124651). */
  profile?: string | null
  /** Desktop theme list — `/skin` is owned client-side, so its arg completions
   *  come from here, not the backend (whose skin list is CLI/TUI-only). */
  skinThemes?: DesktopThemeCommandOption[]
  activeSkin?: string
  /** Skip eager catalog warm-up while a session switch or gateway swap is in flight. */
  deferWarmup?: boolean
}): SlashCompletions {
  const { gateway, sessionId, profile, skinThemes, activeSkin, deferWarmup = false } = options
  const { locale } = useI18n()
  const enabled = Boolean(gateway)
  const epoch = useStore($slashCompletionsEpoch)
  const activeProfile = useStore($activeGatewayProfile)
  const connection = useStore($connection)

  const sessionParams = useMemo(
    () => (sessionId ? { session_id: sessionId } : profile ? { profile } : {}),
    [sessionId, profile]
  )

  // Session-scoped lookups go to the session's owner (#141583); the owner is
  // resolved per call and folded into every cache key, so an answer from one
  // backend is never replayed for another.
  const keysFor = useCallback(() => {
    const owner = completionOwner(sessionId)
    const connKey = connection?.connectionId || (connection ? `${connection.mode ?? 'local'}:${connection.baseUrl ?? ''}` : 'default')
    const rawOwnerKey = owner ? completionOwnerKey(owner) : ''
    const ownerKey = owner
      ? rawOwnerKey.includes('::')
        ? rawOwnerKey
        : `${connKey}::${rawOwnerKey}`
      : `${connKey}::${profile?.trim() || activeProfile || 'default'}`
    const scopeKey = sessionId ? `${ownerKey}:${sessionId}` : ownerKey

    return { catalogKey: scopeKey ? `catalog:${scopeKey}` : 'catalog', owner, scopeKey }
  }, [activeProfile, connection, sessionId, profile])

  // Warm argument_mode before the first `/` so Space treats /review as text.
  useEffect(() => {
    if (!gateway || deferWarmup) {
      return
    }

    const { catalogKey, owner } = keysFor()

    void cachedSlashCompletion(catalogKey, () =>
      requestCompletion<CommandsCatalogLike>(gateway, owner, 'commands.catalog', sessionParams)
    )
      .then(catalog => {
        filterDesktopCommandsCatalog(catalog, sessionId)
      })
      .catch(() => {
        // Next keystroke retries; don't block the composer on a warm-up miss.
      })
  }, [deferWarmup, gateway, epoch, keysFor, sessionId, sessionParams])

  const fetcher = useCallback(
    async (query: string): Promise<CompletionPayload> => {
      if (!gateway) {
        return { items: [], query }
      }

      const text = `/${query}`

      // The desktop owns /skin entirely (client-side theme context). Surface its
      // theme list inside this single popover instead of a bespoke one, and skip
      // the backend skin completions (which describe CLI/TUI skins that don't
      // apply here). Matches once we're past `/skin ` into the arg stage.
      const skinArg = /^\/skin\s+(.*)$/is.exec(text)

      if (skinArg && skinThemes) {
        const items = desktopSkinSlashCompletions(skinThemes, activeSkin ?? '', skinArg[1] ?? '').map(entry => ({
          text: entry.text,
          display: entry.display,
          meta: entry.meta,
          group: 'Themes'
        }))

        return { items, query }
      }

      // /resume (and its aliases) completes recent sessions inline — the same
      // client-side list the picker overlay shows — instead of the backend
      // (whose /resume opens an interactive TUI picker we can't render here).
      const sessionArg = /^\/(?:resume|sessions|switch)\s+(.*)$/is.exec(text)

      if (sessionArg) {
        return { items: sessionCompletions(sessionArg[1] ?? ''), query }
      }

      const { catalogKey, owner, scopeKey } = keysFor()

      try {
        if (!query) {
          const catalog = filterDesktopCommandsCatalog(
            await cachedSlashCompletion(catalogKey, () =>
              requestCompletion<CommandsCatalogLike>(gateway, owner, 'commands.catalog', sessionParams)
            ),
            sessionId
          )

          // Prefer the categorized layout so the popover renders section headers
          // (Session, Tools & Skills, ...). Fall back to the flat list when the
          // backend didn't categorize.
          const sections = catalog.categories?.length ? catalog.categories : [{ name: '', pairs: catalog.pairs ?? [] }]

          const items = sections.flatMap<CompletionEntry>(section =>
            section.pairs.map(([command, meta]) => ({
              text: command,
              display: command,
              group: section.name || undefined,
              meta
            }))
          )

          // Skill commands reach us only through the flat `pairs` list — the
          // backend categorizes registry commands but appends skills
          // uncategorized, so the categorized layout alone drops every skill
          // from the bare `/` list even though typing `/wo` offers them.
          // Re-add the leftovers under one Skills header (which also gives them
          // the skill pill accent and makes them offerable mid-message).
          const categorized = new Set(items.map(item => item.text.toLowerCase()))
          const skillRows: CompletionEntry[] = []

          for (const [command, meta] of catalog.pairs ?? []) {
            if (!categorized.has(command.toLowerCase()) && isDesktopSlashExtensionCommand(command)) {
              skillRows.push({ text: command, display: command, group: 'Skills', meta })
            }
          }

          // Browsing, not searching: rank the skills the user actually reaches
          // for to the top and drop never-used built-ins entirely. Typing a
          // query takes the other branch, where nothing is hidden.
          items.push(...rankSkillCommands(skillRows, catalog.skills, { pruneUnusedBuiltins: true }))

          return { items, query }
        }

        const result = await cachedSlashCompletion(`slash:${scopeKey}:${text.toLowerCase()}`, () =>
          requestCompletion<{ items?: CompletionEntry[]; replace_from?: number }>(gateway, owner, 'complete.slash', {
            text,
            ...sessionParams
          })
        )

        // Arg-completion items (replace_from > 1) carry just the arg stub —
        // e.g. complete.slash returns `{text: "alice"}` for `/personality alic`
        // with replace_from = 14. Rewrite those entries so the popover inserts
        // the full `/personality alice` token instead of stranding `/alice`.
        const replaceFrom = typeof result.replace_from === 'number' ? result.replace_from : 1
        const isArgCompletion = replaceFrom > 1
        const prefix = isArgCompletion ? text.slice(0, replaceFrom) : ''

        // Commands narrowed by `desktop_subcommands` (e.g. /skills exposes
        // only its review slice here) must not suggest the subcommands the
        // exec gate would refuse — filter before the arg-stub rewrite so the
        // token under test is the bare subcommand word.
        const scopedItems = filterDesktopSubcommandCompletions(text, result.items ?? [], { isArgCompletion })

        // An alias the user typed to completion (`/reset`) must surface even
        // though aliases are hidden while browsing — otherwise the popover
        // says "no matches" for a command Enter happily executes (#57641).
        // Only an EXACT match unlocks it; a partial prefix keeps hiding.
        const exactAliasQuery = isArgCompletion ? undefined : commandText(query).toLowerCase()

        const decorated = scopedItems
          .map(item => {
            if (!isArgCompletion) {
              return item
            }

            const argText = typeof item.text === 'string' ? item.text : ''

            return { ...item, text: `${prefix}${argText}` }
          })
          .filter(
            item => isArgCompletion || isDesktopSlashSuggestionWithOptions(item.text, { exactAlias: exactAliasQuery })
          )
          .map(item => ({
            ...item,
            // Arg suggestions (e.g. `/handoff <platform>`) live under one
            // header; otherwise split skills out from built-in commands.
            // Kind comes from the backend — the desktop table is a visibility
            // gate (`isDesktopSlashSuggestion`), not a classifier.
            group: isArgCompletion ? 'Options' : slashCompletionGroup(item.text, item.kind),
            // Arg items carry their own meta (the personality/toolset/platform
            // blurb). Only command rows get the registry description — looking
            // one up for `/personality none` would clobber it with the parent
            // command's text.
            meta: isArgCompletion ? textValue(item.meta) : desktopSlashDescription(item.text, textValue(item.meta))
          }))

        // Keep each group contiguous so headers render once: Commands before
        // Skills (stable within a group, preserving backend relevance order).
        // Do not re-sort skills by usage here — complete.slash already ranked
        // by fuzzy score, then usage. A second usage pass buried exact name
        // matches that the table had mis-filed as skills.
        const groupOrder = ['Commands', 'Skills', 'Options']

        if (isArgCompletion) {
          return { items: decorated, query }
        }

        const items = [...decorated].sort(
          (a, b) => groupOrder.indexOf(a.group ?? '') - groupOrder.indexOf(b.group ?? '')
        )

        return { items, query }
      } catch {
        return { items: [], query }
      }
    },
    [gateway, skinThemes, activeSkin, keysFor, sessionId, sessionParams]
  )

  const toItem = useCallback((entry: CompletionEntry, index: number): Unstable_TriggerItem => {
    const command = commandText(entry.text)
    const display = textValue(entry.display, commandText(entry.text))
    const meta = textValue(entry.meta)

    const metadata: SlashItemMetadata = {
      command,
      display,
      meta,
      group: textValue(entry.group),
      action: textValue(entry.action),
      // Provide rawText so hermesDirectiveFormatter.serialize uses the
      // direct-insertion path instead of the legacy @type:id fallback.
      // Without this, the item.id (which includes a "|index" suffix for
      // trigger-adapter uniqueness) leaks into the serialized chip text
      // and the submitted command.
      rawText: command
    }

    return {
      id: `${entry.text}|${index}`,
      type: 'slash',
      label: display.startsWith('/') ? display.slice(1) : display,
      ...(meta ? { description: meta } : {}),
      metadata
    }
  }, [])

  // Mirrors the fetcher's branching: the `/skin` and `/resume` arg stages are
  // answered from client-side state, so they never wait on the network; every
  // other query is served from the completion cache when it's still warm.
  const isCached = useCallback(
    (query: string) => {
      const text = `/${query}`

      if ((skinThemes && /^\/skin\s+/is.test(text)) || /^\/(?:resume|sessions|switch)\s+/is.test(text)) {
        return true
      }

      const { catalogKey, scopeKey } = keysFor()

      return hasCachedSlashCompletion(query ? `slash:${scopeKey}:${text.toLowerCase()}` : catalogKey)
    },
    [skinThemes, keysFor]
  )

  const live = useLiveCompletionAdapter({ enabled, epoch: `${epoch}:${locale}:${keysFor().scopeKey}`, fetcher, isCached, toItem })
  // Slash commands come after setup: none in the onboarding chat until its run ends.
  const off = useStore(useMemo(() => onboardingChatStore(sessionId ?? null), [sessionId]))
  const setupGuide = useStore($setupGuideOnboarding)

  return off && !setupGuide ? { adapter: null, loading: false } : live
}
