import { useStore } from '@nanostores/react'
import { useIsFetching } from '@tanstack/react-query'
import { useMemo } from 'react'

import { codiconIcon } from '@/components/ui/codicon'
import type { IconComponent } from '@/lib/icons'
import { askHermes } from '@/store/ask-hermes'
import { $projectTreeLoading } from '@/store/projects'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'

import { SettingsCard } from '../settings/settings-card'

import { useAskHermesCopy } from './ask-hermes-copy'

const AskIcon = codiconIcon('comment-discussion')

/** Query keys whose answers add rows to the palette (index.tsx, use-settings-search.ts). */
const ROW_SOURCES = new Set<unknown>([
  'command-palette',
  'desktop-settings-search-env-vars',
  'desktop-settings-search-plugins',
  'hermes-config-record',
  'hermes-config-schema'
])

/** The pages that search everything, or all settings; the others pick one thing from a short list. */
const ASK_PAGES = new Set<null | string>([null, 'settings'])

interface AskHermesGroup {
  items: { disabled: boolean; icon: IconComponent; id: string; label: string; run: () => void }[]
}

/** Whether rows that could match the typed text may still arrive. */
function useRowsLoading(): boolean {
  const fetching = useIsFetching({ predicate: query => ROW_SOURCES.has(query.queryKey[0]) }) > 0

  return useStore($projectTreeLoading) || fetching
}

/** Not in the classic shell, and not for a visitor who has to sign up before anything runs. */
function useCanAskHermes(): boolean {
  const portal = usePortalShell()

  return !useStore($signUpRequired) && portal
}

/**
 * The palette's matches, then "Ask Hermes: “…”": the typed text as a question for a new chat. It goes
 * in after ranking, so it is last whatever matches. Alone it is the marked row, so Enter asks; until
 * every source of rows has answered it is alone only for now, and cannot be chosen: Enter for a chat
 * that is not listed yet must not send a message. It has another id then, for which useTopRow marks
 * the row once it can be chosen.
 */
export function useWithAskHermes<Group extends { items: unknown[] }>(
  matches: Group[],
  search: string,
  page: null | string
): (AskHermesGroup | Group)[] {
  const copy = useAskHermesCopy()
  const loading = useRowsLoading()
  const canAsk = useCanAskHermes()
  const text = search.trim()
  const waits = loading && matches.length === 0

  return useMemo(() => {
    if (!canAsk || !text || !ASK_PAGES.has(page)) {
      return matches
    }

    const row = {
      disabled: waits,
      icon: AskIcon,
      id: waits ? 'ask-hermes-loading' : 'ask-hermes',
      label: copy.row(text),
      run: () => askHermes(text)
    }

    return [...matches, { items: [row] }]
  }, [canAsk, copy, matches, page, text, waits])
}

/** The same row under a Settings page's own search results. */
export function AskHermesSettingsRow({ onSelect, query }: { onSelect?: () => void; query: string }) {
  const copy = useAskHermesCopy()
  const text = query.trim()

  if (!useCanAskHermes() || !text) {
    return null
  }

  return (
    <SettingsCard classicClassName="grid gap-1">
      <button
        className="flex w-full items-center gap-3 px-3 py-2 text-left transition-colors hover:bg-accent/50 focus-visible:bg-accent/50 focus-visible:outline-none"
        data-slot="ask-hermes"
        onClick={() => {
          onSelect?.()
          askHermes(text)
        }}
        type="button"
      >
        <AskIcon className="size-4 shrink-0 text-muted-foreground" />
        <span className="min-w-0 truncate text-[length:var(--conversation-text-font-size)] text-foreground">
          {copy.row(text)}
        </span>
      </button>
    </SettingsCard>
  )
}
