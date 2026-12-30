import { resolveStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import { translateNow } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { notifyError } from '@/store/notifications'
import { type OpenTabChat, ownTabRow } from '@/store/open-tab-chat'
import { $profiles } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

type FailureKey = 'archiveFailed' | 'branchFailed' | 'deleteFailed' | 'unarchiveFailed'

/** With one machine and one agent an id names one chat, so a chat no list has loaded is still safe. */
const singleOwner = () => $profiles.get().length <= 1 && ($connectionsRegistry.get()?.connections.length ?? 0) <= 1

/**
 * Run a tab's action on the chat the tab shows. `shown` is what its menu was drawn from: the row is
 * read again for that same owner, and asked of that machine when no list has it. Without a matching
 * row the action is refused; another machine's copy is never a stand-in.
 */
export async function runOnTabChat(
  storedSessionId: string,
  shown: Pick<OpenTabChat, 'certain' | 'ownerRoute'>,
  failure: FailureKey,
  run: (row: SessionInfo | undefined) => unknown
): Promise<void> {
  const { certain, ownerRoute } = shown
  let row = certain ? ownTabRow(storedSessionId, ownerRoute) : undefined

  if (!row && ownerRoute) {
    const found = await resolveStoredSession(storedSessionId, ownerRoute)

    row = found && {
      ...found,
      connection_id: ownerRoute.connectionId,
      profile: ownerRoute.targetProfile || ownerRoute.profile
    }
  }

  if (row || (certain && !ownerRoute && singleOwner())) {
    await run(row)
  } else {
    notifyError(new Error('Session ownership could not be resolved'), translateNow(`desktop.${failure}`))
  }
}
