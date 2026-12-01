import { useMemo } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { useI18n } from '@/i18n'
import { Flame, Snowflake } from '@/lib/icons'
import { promptCacheUntilLabel, usePromptCacheState } from '@/lib/statusbar'

/** The prompt cache's live/cold pill. Two states, judged at the deadline: live (the next message reuses
 *  the cache), with the time left so you know whether you can step away, or cold (it re-processes the whole
 *  prompt). Absent until the session has a known cache window; a keep-alive's `session.usage` frame moves the
 *  deadline on, so a covered pause stays live. */
export function usePromptCacheStatusbarItem(warmUntil: number | undefined): StatusbarItem {
  const copy = useI18n().t.shell.statusbar
  const { live, timeLeft } = usePromptCacheState(warmUntil)

  return useMemo<StatusbarItem>(
    () => ({
      className: live ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400',
      hidden: live === undefined,
      icon: live ? <Flame className="size-3" /> : <Snowflake className="size-3" />,
      id: 'prompt-cache',
      label: live ? `${copy.promptCacheLive} · ${timeLeft}` : copy.promptCacheCold,
      title:
        live && warmUntil !== undefined
          ? copy.promptCacheLiveTitle(promptCacheUntilLabel(warmUntil))
          : copy.promptCacheColdTitle,
      toggleLabel: copy.togglePromptCache,
      variant: 'text'
    }),
    [copy, live, timeLeft, warmUntil]
  )
}
