import { host, queryClient } from '@hermes/plugin-sdk'
import { QueryObserver } from '@tanstack/react-query'

import {
  $botMeta,
  ROSTER_FOCUS_MIN_GAP_MS,
  ROSTER_POLL_BACKSTOP_MS,
  ROSTER_SESSION_CHANGE_DEBOUNCE_MS,
  ROSTER_SESSION_CHANGE_GAP_MS,
  rosterQueryOptions,
  rosterWindowIsViewed
} from './data'
import { $activityToasts } from './roster-actions'
import { sortRosterBots } from './roster-pane-derivation'
import { publishRosterSnapshot } from './roster-pane-lifecycle'
import { adoptBotSectionsFromMeta } from './user-sections'

type RosterSnapshot = Awaited<ReturnType<ReturnType<typeof rosterQueryOptions>['queryFn']>>

const followsChanges = () => rosterWindowIsViewed() || $activityToasts.get()

/**
 * The roster's publisher where the shell hosts no Bots pane (the redesign's Agents page): the
 * pane is otherwise the only thing that keeps the shared roster state live, and every other
 * reader — the redesign's agent rows and group chats, the chat-empty card, group membership,
 * hidden bots, Screen auto-raise — would see an empty roster. It observes the pane's own query
 * on a slow focus-gated backstop (`ROSTER_POLL_BACKSTOP_MS`), refreshes promptly (coalesced)
 * on `sessions.changed` (while the window is away too, when the user asked for activity
 * notifications: they come from this roster), catches up on window return when stale, re-keys with the active
 * connection, refetches when the socket opens, and publishes each new `profiles`/`sources`
 * pair exactly as the pane does. Returns the stop function.
 */
export function startRosterPublisher(): () => void {
  let viewed = rosterWindowIsViewed()
  let dirtyWhileAway = false
  let lastSessionRefetchAt = 0
  let sessionTimer: null | ReturnType<typeof setTimeout> = null

  const optionsFor = (connectionId: null | string) =>
    rosterQueryOptions(connectionId, { pollMs: viewed ? ROSTER_POLL_BACKSTOP_MS : false })

  const observer = new QueryObserver(queryClient, optionsFor(host.state.connectionId.get()))
  let published: { profiles?: unknown; sources?: unknown } = {}

  const publish = (data: RosterSnapshot | undefined) => {
    const live = Array.isArray(data?.profiles) ? data.profiles : null

    if (!live || (published.profiles === live && published.sources === data?.sources)) {
      return
    }

    published = { profiles: live, sources: data?.sources }
    const allMeta = $botMeta.get()
    const { roster } = sortRosterBots(live, allMeta)

    publishRosterSnapshot({ data, roster, allMeta, activeSourceRoster: roster.filter(bot => !bot.remoteSource) })
    // Sections filed on another desktop are rebuilt into this desktop's own list from the ids and
    // names the members' ui_meta already carries. Read-only: a background publish never writes a
    // bot (the pane's name backfill is the pane's, while it is open), so it cannot replay a stale
    // decision over a newer one made on another desktop. Only the user's own filing writes.
    adoptBotSectionsFromMeta(roster, allMeta)
  }

  const syncViewed = () => {
    const next = rosterWindowIsViewed()
    const changed = next !== viewed

    if (changed) {
      viewed = next
      observer.setOptions(optionsFor(host.state.connectionId.get()))
    }

    if (viewed && host.state.gateway.get() === 'open') {
      const updatedAt = observer.getCurrentResult().dataUpdatedAt

      if (dirtyWhileAway || Date.now() - updatedAt >= ROSTER_FOCUS_MIN_GAP_MS) {
        dirtyWhileAway = false
        void observer.refetch()
      }
    } else if (changed && !followsChanges() && sessionTimer !== null) {
      clearTimeout(sessionTimer)
      sessionTimer = null
      dirtyWhileAway = true
    }
  }

  const stopResults = observer.subscribe(result => publish(result.data))
  publish(observer.getCurrentResult().data)

  const stopConnection = host.state.connectionId.listen(connectionId => observer.setOptions(optionsFor(connectionId)))

  const stopGateway = host.state.gateway.listen(state => {
    if (state === 'open') {
      dirtyWhileAway = false
      void observer.refetch()
    }
  })

  const stopSessionsChanged =
    typeof host.onEvent === 'function'
      ? host.onEvent('sessions.changed', () => {
          if (host.state.gateway.get() !== 'open') {
            return
          }

          if (!followsChanges()) {
            dirtyWhileAway = true

            return
          }

          if (sessionTimer !== null) {
            return
          }

          const since = Date.now() - lastSessionRefetchAt
          const delay =
            since >= ROSTER_SESSION_CHANGE_GAP_MS
              ? ROSTER_SESSION_CHANGE_DEBOUNCE_MS
              : ROSTER_SESSION_CHANGE_GAP_MS - since

          sessionTimer = setTimeout(() => {
            sessionTimer = null

            if (!followsChanges() || host.state.gateway.get() !== 'open') {
              dirtyWhileAway = true

              return
            }

            lastSessionRefetchAt = Date.now()
            void observer.refetch({ cancelRefetch: false })
          }, delay)
        })
      : null

  const onPowerResume = () => {
    if (host.state.gateway.get() === 'open') {
      dirtyWhileAway = false
      void observer.refetch()
    }
  }

  let stopPower: (() => void) | undefined

  if (typeof window !== 'undefined' && typeof document !== 'undefined') {
    window.addEventListener('focus', syncViewed)
    window.addEventListener('blur', syncViewed)
    document.addEventListener('visibilitychange', syncViewed)
    stopPower = window.hermesDesktop?.onPowerResume?.(onPowerResume)
  }

  return () => {
    if (sessionTimer !== null) {
      clearTimeout(sessionTimer)
      sessionTimer = null
    }

    stopSessionsChanged?.()
    stopPower?.()

    if (typeof window !== 'undefined' && typeof document !== 'undefined') {
      window.removeEventListener('focus', syncViewed)
      window.removeEventListener('blur', syncViewed)
      document.removeEventListener('visibilitychange', syncViewed)
    }

    stopResults()
    stopConnection()
    stopGateway()
    observer.destroy()
  }
}
