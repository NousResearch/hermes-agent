import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'

import { resolveStoredSession } from './utils'

/** Whether a gateway lists the chat. A row kept from the last launch only says one did then. A
 *  lookup that fails is inconclusive, and counts as not listed. */
export async function listedByGateway(storedSessionId: string): Promise<boolean> {
  const row = await resolveStoredSession(storedSessionId).catch(() => undefined)

  return Boolean(row && !isSidebarSnapshotRow(row))
}
