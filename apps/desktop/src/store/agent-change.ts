import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { normalizeProfileKey } from './profile'
import { $connection } from './session'

/** An agent (a profile on one connection) was renamed, or deleted when `to` is null. */
export interface AgentChange {
  connectionId: string
  from: string
  to: null | string
}

const listeners = new Set<(change: AgentChange) => void>()

/** For stores that keep agent names but load too much for the rename and delete paths to import. */
export function onAgentChange(listener: (change: AgentChange) => void): void {
  listeners.add(listener)
}

/** Its machine confirmed the change. No `connectionId` means the machine this window is on. */
export function announceAgentChange(
  connectionId: null | string | undefined,
  profile: string,
  renamedTo: null | string
): void {
  const change: AgentChange = {
    connectionId: (connectionId ?? $connection.get()?.connectionId)?.trim() || LOCAL_CONNECTION_ID,
    from: normalizeProfileKey(profile),
    to: renamedTo && normalizeProfileKey(renamedTo)
  }

  if (change.from !== change.to) {
    listeners.forEach(listener => listener(change))
  }
}
