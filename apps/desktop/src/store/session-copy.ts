import type { SessionInfo } from '@/types/hermes'

import { $primaryGatewayRoute } from './gateway-primary-route'

/** Which chat a row is, next to another row with the same id. */
export type SessionCopy = Pick<SessionInfo, 'connection_id' | 'profile'>

/** The machine an untagged row belongs to: the window's primary. Undefined when that is a remote
 *  the registry does not name. */
export function primaryConnectionId(): string | undefined {
  const { connectionId, mode } = $primaryGatewayRoute.get()

  return connectionId?.trim() || (mode === 'remote' ? undefined : 'local')
}

/** Whether two same-id rows are certainly different chats: a profile copied to a second machine
 *  carries its chat ids along (#92454). A half neither row names proves nothing. */
export function isOtherCopy(left: SessionCopy, right: SessionCopy): boolean {
  const differ = (a?: string, b?: string) => Boolean(a && b && a !== b)
  const machine = (row: SessionCopy) => row.connection_id?.trim() || primaryConnectionId()

  return differ(machine(left), machine(right)) || differ(left.profile?.trim(), right.profile?.trim())
}
