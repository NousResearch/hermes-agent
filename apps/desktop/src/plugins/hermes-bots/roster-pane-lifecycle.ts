import { atom, host } from '@hermes/plugin-sdk'
import { useEffect } from 'react'

import { $lastRoster } from './data'
import type { useRoster } from './data'
import { displayName } from './labels'
import { pullServerAvatars } from './profile-ops'
import { trackInboundActivity } from './roster-actions'
import { botRosterMeta, botWorkspaceOwnerKey } from './routing'
import { backfillMessagingProtocol } from './soul'
import type { GatewaySource } from './types'
import type { BotMeta, RosterRow } from './types'

/** Last source inventory returned by the desktop-wide agent roster. */
export const $lastSources = atom<GatewaySource[]>([])

interface RosterSnapshotInput {
  data: ReturnType<typeof useRoster>['data']
  live: RosterRow[] | null
  roster: RosterRow[]
  allMeta: Record<string, BotMeta>
  activeSourceRoster: RosterRow[]
}

/** Publish the tab caption for every bot chat: the bot's own display name, except the `default`
 *  profile, whose real identity is the signed-in Unitalk agent name the sidebar and Settings show
 *  (#99152 keeps the tab naming the bot, not its placeholder stored title). */
export function publishWorkspaceOwnerLabels(roster: RosterRow[], allMeta: Record<string, BotMeta>) {
  const agentName = host.state?.unitalkAgentName?.get?.() ?? null
  let needsAgentName = false

  roster.forEach(bot => {
    const isDefault = String(bot?.name ?? '').trim().toLowerCase() === 'default'

    if (isDefault && !agentName) {
      needsAgentName = true
    }

    const base = displayName(bot, botRosterMeta(bot, allMeta))

    host.setWorkspaceOwnerLabel?.(botWorkspaceOwnerKey(bot), isDefault && agentName ? agentName : base)
  })

  // Load the name once when the default bot is present and it is not in hand yet;
  // the listener in plugin.tsx re-publishes the labels when it lands.
  if (needsAgentName) {
    void host.refreshUnitalkAgent?.()
  }
}

/** Publish one roster snapshot to the shared state every Bot Mode reader and the shell use: the
 *  roster atom, tab owner labels, the source inventory, and the per-snapshot side effects (avatar
 *  pulls, inbound activity, messaging-protocol backfill). The Bots pane publishes while it is
 *  mounted; where the shell hosts no pane, the headless publisher does (`roster-publisher.ts`). */
export function publishRosterSnapshot({
  data,
  roster,
  allMeta,
  activeSourceRoster
}: Omit<RosterSnapshotInput, 'live'>) {
  // Offline-owner ghosts belong only to the pane's render. Shared roster state
  // feeds merge caching, group membership, creation, and durable sync.
  $lastRoster.set(roster.filter(row => !row?.ghost))
  // Tabs caption a bot chat by its bot (#99152); republished with the
  // roster so a rename follows and tiles restored at boot resolve.
  publishWorkspaceOwnerLabels(roster, allMeta)

  if (Array.isArray(data?.sources)) {
    $lastSources.set(data.sources)
  }

  // Names were already reconciled when the snapshot was fetched
  // (data.ts::fetchRosterSnapshot), for every reader, pane open or not.
  pullServerAvatars(activeSourceRoster)
  trackInboundActivity(roster)
  backfillMessagingProtocol(activeSourceRoster)
}

export function usePublishRosterSnapshot({ data, live, roster, allMeta, activeSourceRoster }: RosterSnapshotInput) {
  useEffect(() => {
    if (!live) {
      return
    }

    // These writes must settle after render: other subscribers of the same
    // atoms would otherwise be updated while BotsPane was still rendering.
    publishRosterSnapshot({ data, roster, allMeta, activeSourceRoster })
    // React Query owns the stable server snapshot; derived arrays intentionally
    // follow that snapshot rather than retriggering on their own atom writes.
    // Key on the `profiles`/`sources` subtrees, not the envelope: every 5 s
    // poll stamps a fresh `fetchedAt`, so the envelope is a new object each
    // tick while structural sharing keeps unchanged subtrees reference-stable.
    // Keying on the envelope republished an identical roster every poll —
    // every $lastRoster subscriber re-rendered and the avatar/meta/activity
    // side effects re-ran with nothing changed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live, data?.sources])
}
