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
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import { $workingSessionIds } from '@/store/session-states'
import { $voiceStreamPaintOwners } from '@/store/voice-stream-paint'

const $activeWork = computed(
  [$workingSessionIds, $sessions, $voiceStreamPaintOwners],
  (workingIds, sessions, voiceOwners): HermesActiveWork => {
    // Name each chat the way its sidebar row does (`sessionTitle`): a turn can
    // run before its title exists (title generation is async, or off), and the
    // row then reads the first prompt. A title-only lookup left the quit
    // dialog saying "1 more" for the chat the sidebar showed by name.
    //
    // Count chats, not ids: `$workingSessionIds` publishes every id a
    // conversation answers to (compression root, tip, middle segments), so one
    // compressed chat is several working ids. Collapse each onto the sidebar
    // row it resolves to, keyed like the row itself (`profile::id`); an id with
    // no row has no aliases either, so it stands for itself.
    const chats = new Map<string, string>()

    for (const id of workingIds) {
      const row = sessions.find(session => sessionMatchesStoredId(session, id))
      const key = row ? `${row.profile ?? ''}::${row.id}` : `::${id}`

      if (!chats.has(key)) {
        chats.set(key, row ? row.title?.trim() || row.preview?.trim() || '' : '')
      }
    }

    const titles = [...chats.values()]

    return {
      count: titles.length,
      titles: titles.filter(Boolean),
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
