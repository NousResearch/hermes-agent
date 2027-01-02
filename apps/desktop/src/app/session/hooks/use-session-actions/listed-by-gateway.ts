import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'

import { probeStoredSession } from './utils'

/** What the gateways say about a chat. `listed`: one lists it. A row kept from the last launch only says
 *  one did then, and a lookup that fails counts as not listed. `otherMachineUnanswered`: it is not listed
 *  here, and another saved machine that could hold it did not say. */
export async function askGateways(
  storedSessionId: string
): Promise<{ listed: boolean; otherMachineUnanswered: boolean }> {
  const probe = await probeStoredSession(storedSessionId).catch(() => undefined)

  return {
    listed: Boolean(probe?.status === 'found' && !isSidebarSnapshotRow(probe.session)),
    otherMachineUnanswered: Boolean(probe?.status === 'inconclusive' && probe.otherMachineUnanswered)
  }
}

/** Whether a gateway lists the chat. */
export async function listedByGateway(storedSessionId: string): Promise<boolean> {
  return (await askGateways(storedSessionId)).listed
}
