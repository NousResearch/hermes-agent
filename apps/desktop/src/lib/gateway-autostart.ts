import type { GatewayServiceStatus, HermesConnection } from '@/global'

/** True only when the window is attached to this computer's own gateway (never remote, SSH or cloud).
 *  An unresolved connection, or one resolving to another registry entry, is not local. */
export function isLocalGatewayTarget(
  connection: Pick<HermesConnection, 'connectionId' | 'mode'> | null | undefined,
  connectionId?: null | string
): boolean {
  if (connection?.mode !== 'local') {
    return false
  }

  return !connectionId || !connection.connectionId || connection.connectionId === connectionId
}

/** Offer the login service only on a first decision: an enabled or installed service, or a recorded
 *  choice, is never re-asked. */
export const shouldOfferGatewayAutostart = (status: GatewayServiceStatus | null | undefined): boolean =>
  Boolean(status?.available && !status.enabled && !status.installed && status.choice === null)
