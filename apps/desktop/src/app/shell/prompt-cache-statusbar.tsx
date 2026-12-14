import type { PromptCacheMiss } from '@hermes/shared'
import { useMemo } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { DropdownMenuLabel, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import type { PromptCacheMissCause, PromptCacheMissConfidence } from '@/i18n/types'
import { Flame, Snowflake } from '@/lib/icons'
import { promptCacheUntilLabel, usePromptCacheState } from '@/lib/statusbar'

/** The prompt cache's live/cold pill. Two states, judged at the deadline: live (the next message reuses
 *  the cache), with the time left so you know whether you can step away, or cold (it re-processes the whole
 *  prompt). Absent until the session has a known cache window; a keep-alive's `session.usage` frame moves the
 *  deadline on, so a covered pause stays live. Once a reply was observed it opens a read-only drilldown: the
 *  last miss with its probable cause and confidence, and expected rebuilds counted apart from surprises. */
export function usePromptCacheStatusbarItem(warmUntil: number | undefined, miss?: PromptCacheMiss): StatusbarItem {
  const copy = useI18n().t.shell.statusbar
  const { live, timeLeft } = usePromptCacheState(warmUntil)

  return useMemo<StatusbarItem>(() => {
    const title =
      live && warmUntil !== undefined
        ? copy.promptCacheLiveTitle(promptCacheUntilLabel(warmUntil))
        : copy.promptCacheColdTitle

    return {
      className: live ? 'text-ds-success' : 'text-ds-warning',
      hidden: live === undefined,
      icon: live ? <Flame className="size-3" /> : <Snowflake className="size-3" />,
      id: 'prompt-cache',
      label: live ? `${copy.promptCacheLive} · ${timeLeft}` : copy.promptCacheCold,
      title,
      toggleLabel: copy.togglePromptCache,
      ...(miss
        ? {
            menuAlign: 'end' as const,
            menuClassName: 'w-80 p-1',
            menuContent: <PromptCacheMissPanel copy={copy} miss={miss} state={title} />,
            variant: 'menu' as const
          }
        : { variant: 'text' as const })
    }
  }, [copy, live, miss, timeLeft, warmUntil])
}

type StatusbarCopy = ReturnType<typeof useI18n>['t']['shell']['statusbar']

const MUTED = 'whitespace-normal font-normal text-[0.6875rem] leading-snug text-(--ui-text-tertiary)'

interface PanelProps {
  copy: StatusbarCopy
  miss: PromptCacheMiss
  state: string
}

function PromptCacheMissPanel({ copy, miss, state }: PanelProps) {
  const last = miss.last
  const cause = last ? (copy.promptCacheMissCause[last.cause as PromptCacheMissCause] ?? last.cause) : undefined

  const confidence = last
    ? (copy.promptCacheMissConfidence[last.confidence as PromptCacheMissConfidence] ?? last.confidence)
    : undefined

  const unreported = miss.observed === 'unreported'

  return (
    <>
      <DropdownMenuLabel className="whitespace-normal">{copy.togglePromptCache}</DropdownMenuLabel>
      <DropdownMenuLabel className={MUTED}>{state}</DropdownMenuLabel>
      <DropdownMenuSeparator />
      <DropdownMenuLabel className="text-xs">{copy.promptCacheMissHeading}</DropdownMenuLabel>
      {unreported ? (
        <DropdownMenuLabel className={MUTED}>{copy.promptCacheMissUnreported}</DropdownMenuLabel>
      ) : last ? (
        <DropdownMenuLabel className="whitespace-normal text-xs font-normal" data-testid="prompt-cache-miss-last">
          {cause} · {confidence} · {promptCacheUntilLabel(last.at)}
        </DropdownMenuLabel>
      ) : (
        <DropdownMenuLabel className={MUTED}>{copy.promptCacheMissNone}</DropdownMenuLabel>
      )}
      {!unreported && (
        <DropdownMenuLabel className={MUTED}>{copy.promptCacheMissCounts(miss.expected, miss.surprises)}</DropdownMenuLabel>
      )}
      {!unreported && miss.recached_tokens > 0 && (
        <DropdownMenuLabel className={MUTED}>
          {copy.promptCacheMissRecached(miss.recached_tokens.toLocaleString())}
        </DropdownMenuLabel>
      )}
      <DropdownMenuSeparator />
      <DropdownMenuLabel className={MUTED}>{copy.promptCacheMissScope}</DropdownMenuLabel>
    </>
  )
}
