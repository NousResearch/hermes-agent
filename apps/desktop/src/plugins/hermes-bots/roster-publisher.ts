import { host, queryClient } from '@hermes/plugin-sdk'
import { QueryObserver } from '@tanstack/react-query'

import { $botMeta, rosterQueryOptions } from './data'
import { sortRosterBots } from './roster-pane-derivation'
import { publishRosterSnapshot } from './roster-pane-lifecycle'
import { adoptBotSectionsFromMeta } from './user-sections'

type RosterSnapshot = Awaited<ReturnType<ReturnType<typeof rosterQueryOptions>['queryFn']>>

/** The headless publisher runs while no Bots pane is on screen: a calm
 *  background backstop, not the pane's live 5s poll. It also must not keep
 *  refetching behind a hidden or unfocused window. */
const ROSTER_BACKSTOP_POLL_MS = 30_000

function publisherOptions(activeConnectionId: null | string | undefined) {
  return {
    ...rosterQueryOptions(activeConnectionId),
    refetchInterval: ROSTER_BACKSTOP_POLL_MS,
    refetchIntervalInBackground: false
  }
}

/**
 * The roster's publisher where the shell hosts no Bots pane (the redesign's Agents page): the
 * pane is otherwise the only thing that keeps the shared roster state live, and every other
 * reader — the redesign's agent rows and group chats, the chat-empty card, group membership,
 * hidden bots, Screen auto-raise — would see an empty roster. It observes the pane's own query
 * (same cache entry, same 5 s poll), re-keys with the active connection, refetches when the
 * socket opens, and publishes each new `profiles`/`sources` pair exactly as the pane does.
 * Returns the stop function.
 */
export function startRosterPublisher(): () => void {
  const observer = new QueryObserver(queryClient, publisherOptions(host.state.connectionId.get()))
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

  const stopResults = observer.subscribe(result => publish(result.data))
  publish(observer.getCurrentResult().data)

  const stopConnection = host.state.connectionId.listen(connectionId =>
    observer.setOptions(publisherOptions(connectionId))
  )

  const stopGateway = host.state.gateway.listen(state => {
    if (state === 'open') {
      void observer.refetch()
    }
  })

  return () => {
    stopResults()
    stopConnection()
    stopGateway()
  }
}
