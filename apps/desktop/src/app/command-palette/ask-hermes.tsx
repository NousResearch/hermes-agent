import { useStore } from '@nanostores/react'
import { useIsFetching } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'

import { codiconIcon } from '@/components/ui/codicon'
import type { IconComponent } from '@/lib/icons'
import { askHermes } from '@/store/ask-hermes'
import { $projectTreeLoading } from '@/store/projects'
import { usePortalShell } from '@/store/shell-variant'
import { $signUpRequired } from '@/store/visitor-access'

import { SettingsCard } from '../settings/settings-card'

import { useAskDestination } from './ask-destination'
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

/** A list that has not answered by now (its machine is off) may never do so. */
const ROWS_WAIT_MS = 4_000

/** The pages that search everything, or all settings; the others pick one thing from a short list. */
const ASK_PAGES = new Set<null | string>([null, 'settings'])

interface AskHermesGroup {
  items: {
    detail?: string
    detailVariant: 'kept'
    disabled: boolean
    icon: IconComponent
    id: string
    label: string
    run: () => void
  }[]
}

/** Whether rows that could match the typed text may still arrive soon. */
function useRowsLoading(): boolean {
  const fetching = useIsFetching({ predicate: query => ROW_SOURCES.has(query.queryKey[0]) }) > 0

  const loading = useStore($projectTreeLoading) || fetching
  const [gaveUp, setGaveUp] = useState(false)

  useEffect(() => {
    if (!loading) {
      return undefined
    }

    const timer = window.setTimeout(() => setGaveUp(true), ROWS_WAIT_MS)

    return () => {
      window.clearTimeout(timer)
      setGaveUp(false)
    }
  }, [loading])

  return loading && !gaveUp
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
  const destination = useAskDestination()
  const text = search.trim()
  const waits = loading && matches.length === 0

  return useMemo(() => {
    if (!canAsk || !text || !ASK_PAGES.has(page)) {
      return matches
    }

    const row = {
      detail: destination.label,
      detailVariant: 'kept' as const,
      disabled: waits,
      icon: AskIcon,
      id: waits ? 'ask-hermes-loading' : 'ask-hermes',
      label: copy.row(text),
      // The agent this row names, whatever comes to the front before it is chosen.
      run: () => askHermes(text, destination.owner)
    }

    return [...matches, { items: [row] }]
  }, [canAsk, copy, destination, matches, page, text, waits])
}

/** The same row under a Settings page's own search results. */
export function AskHermesSettingsRow({ onSelect, query }: { onSelect?: () => void; query: string }) {
  const copy = useAskHermesCopy()
  const destination = useAskDestination()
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
          askHermes(text, destination.owner)
        }}
        type="button"
      >
        <AskIcon className="size-4 shrink-0 text-muted-foreground" />
        <span className="min-w-0 truncate text-[length:var(--conversation-text-font-size)] text-foreground">
          {copy.row(text)}
        </span>
        {destination.label && (
          <span className="shrink-0 text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
            {destination.label}
          </span>
        )}
      </button>
    </SettingsCard>
  )
}
