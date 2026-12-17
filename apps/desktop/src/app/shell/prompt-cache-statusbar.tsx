import { useMemo } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { useI18n } from '@/i18n'
import { Flame, Snowflake } from '@/lib/icons'
import { promptCacheUntilLabel, usePromptCacheState } from '@/lib/statusbar'

/** The prompt cache's live/cold pill, judged at the deadline: live (the next message reuses the cache), with
 *  the time left so you know whether you can step away, or cold (it re-processes the whole prompt). Live is
 *  only claimed when the last reply reported reading the cache (`evidence: 'confirmed'`); a window the TTL
 *  clock alone vouches for (a write-only reply, a restored session, an older backend that sends no evidence)
 *  reads "likely live" in a neutral colour. Absent until the session has a known cache window; a keep-alive's
 *  `session.usage` frame moves the deadline on, so a covered pause stays live. */
export function usePromptCacheStatusbarItem(warmUntil: number | undefined, evidence?: string): StatusbarItem {
  const copy = useI18n().t.shell.statusbar
  const { live, timeLeft } = usePromptCacheState(warmUntil)
  const confirmed = evidence === 'confirmed'

  return useMemo<StatusbarItem>(() => {
    const until = warmUntil !== undefined ? promptCacheUntilLabel(warmUntil) : ''

    return {
      className: !live ? 'text-ds-warning' : confirmed ? 'text-ds-success' : 'text-(--ui-text-tertiary)',
      hidden: live === undefined,
      icon: live ? <Flame className="size-3" /> : <Snowflake className="size-3" />,
      id: 'prompt-cache',
      label: live
        ? `${confirmed ? copy.promptCacheLive : copy.promptCacheEstimated} · ${timeLeft}`
        : copy.promptCacheCold,
      title: !live
        ? copy.promptCacheColdTitle
        : confirmed
          ? copy.promptCacheLiveTitle(until)
          : copy.promptCacheEstimatedTitle(until),
      toggleLabel: copy.togglePromptCache,
      variant: 'text'
    }
  }, [confirmed, copy, live, timeLeft, warmUntil])
}
