import { ambientOwnerConnectionId } from '@/api/client'
import { resolveStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import { getSession } from '@/hermes'
import { translateNow } from '@/i18n'
import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { currentGatewaySwitchToken, isCurrentGatewaySwitch } from '@/store/gateway-switch'
import { notifyError } from '@/store/notifications'
import { type OpenTabChat, ownTabRow } from '@/store/open-tab-chat'
import { $profiles } from '@/store/profile'
import { primaryConnectionId } from '@/store/session-copy'
import { $sessionTiles, tileOpenedElsewhere } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

type FailureKey = 'archiveFailed' | 'branchFailed' | 'deleteFailed' | 'unarchiveFailed'

/** With one machine and one agent an id names one chat, so a chat no list has loaded is still safe. */
const singleOwner = () => $profiles.get().length <= 1 && ($connectionsRegistry.get()?.connections.length ?? 0) <= 1

const isGone = (error: unknown) => /\b404\b.*session not found/i.test(String(error))

/**
 * The chat no list has loaded, asked of the agents of the machine its tab was opened on (`profile`
 * when that much is known). Only a single holder counts: two, or an agent that did not answer, leave
 * it open whose chat the tab shows.
 */
async function lookUpTabRow(storedSessionId: string, profile: string | undefined): Promise<SessionInfo | undefined> {
  const switchToken = currentGatewaySwitchToken()
  const connectionId = ambientOwnerConnectionId()
  const agents = profile ? [profile] : $profiles.get().map(({ name }) => name)

  if ($sessionTiles.get().some(tile => tile.storedSessionId === storedSessionId && tileOpenedElsewhere(tile))) {
    return undefined
  }

  const answers = await Promise.all(
    agents.map(agent =>
      getSession(storedSessionId, agent).then(
        found => ({ ...found, profile: agent }),
        (error: unknown) => (isGone(error) ? null : undefined)
      )
    )
  )

  const found = answers.filter(answer => answer !== null)

  if (
    found.length !== 1 ||
    !found[0] ||
    !isCurrentGatewaySwitch(switchToken) ||
    ambientOwnerConnectionId() !== connectionId
  ) {
    return undefined
  }

  return stampRowsWithOwningConnection(found as SessionInfo[], connectionId, connectionId !== primaryConnectionId())[0]
}

/**
 * Run a tab's action on the chat the tab shows. `shown` is what its menu was drawn from: the row is
 * read again for that same owner, and asked of that machine when no list has it. Without a matching
 * row the action is refused; another machine's copy is never a stand-in.
 */
export async function runOnTabChat(
  storedSessionId: string,
  shown: Pick<OpenTabChat, 'certain' | 'ownerRoute' | 'profile'>,
  failure: FailureKey,
  run: (row: SessionInfo | undefined) => unknown
): Promise<void> {
  const { certain, ownerRoute, profile } = shown
  const unnamed = certain && !ownerRoute
  let row = certain ? ownTabRow(storedSessionId, ownerRoute) : undefined

  if (!row && ownerRoute) {
    const found = await resolveStoredSession(storedSessionId, ownerRoute)

    row = found && {
      ...found,
      connection_id: ownerRoute.connectionId,
      profile: ownerRoute.targetProfile || ownerRoute.profile
    }
  } else if (!row && unnamed && !singleOwner()) {
    row = await lookUpTabRow(storedSessionId, profile)
  }

  if (row || (unnamed && singleOwner())) {
    await run(row)
  } else {
    notifyError(new Error('Session ownership could not be resolved'), translateNow(`desktop.${failure}`))
  }
}
