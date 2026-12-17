/**
 * Mirror of "which chats are mid-turn" to the main process.
 *
 * The renderer is the only side that knows a turn is in flight, and the main
 * process is the only side that can intercept a quit. This module bridges the
 * two: it publishes a small summary on every membership change, and
 * `electron/quit-guard.ts` turns that into the confirmation dialog.
 *
 * Imported for its side effect from `main.tsx`, alongside `store/translucency`.
 */

import { computed } from 'nanostores'

import type { HermesActiveWork } from '@/global'
import { $sessions } from '@/store/session'
import { $workingSessionIds } from '@/store/session-states'
import { $voiceStreamPaintOwners } from '@/store/voice-stream-paint'

const $activeWork = computed(
  [$workingSessionIds, $sessions, $voiceStreamPaintOwners],
  (workingIds, sessions, voiceOwners): HermesActiveWork => {
    // Name each chat the way its sidebar row does (`sessionTitle`): a turn can
    // run before its title exists (title generation is async, or off), and the
    // row then reads the first prompt. A title-only lookup left the quit
    // dialog saying "1 more" for the chat the sidebar showed by name.
    const titleById = new Map(
      sessions.map(session => [session.id, session.title?.trim() || session.preview?.trim() || ''])
    )

    return {
      count: workingIds.length,
      titles: workingIds.map(id => titleById.get(id) ?? '').filter(Boolean),
      // Auto-speak waits for completed replies; only local conversations need live text.
      ...(voiceOwners > 0 ? { voiceActive: true } : {})
    }
  }
)

if (typeof window !== 'undefined') {
  // `$sessions` republishes on unrelated churn (previews, heartbeats), so only
  // send when the summary itself moved — this crosses a process boundary.
  let lastSent = ''

  $activeWork.subscribe(work => {
    const next = JSON.stringify(work)

    if (next === lastSent) {
      return
    }

    lastSent = next
    window.hermesDesktop?.setActiveWork?.(work)
  })
}
