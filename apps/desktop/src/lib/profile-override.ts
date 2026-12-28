import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { sessionFileOwnerScope } from '@/api/client'
import type { DesktopFsSessionScope } from '@/lib/desktop-fs'

/** Whether a "This device" profile is routed to another gateway by its own saved override. Reads the
 *  saved setting only: an image on this disk must not wait for a gateway. */
export async function profileRunsElsewhere(profile?: null | string): Promise<boolean> {
  if (!profile) {
    return false
  }

  try {
    const config = await window.hermesDesktop?.getConnectionConfig?.(profile)

    return Boolean(config && config.mode !== 'local')
  } catch {
    return false
  }
}

/** Whether a "This device" chat's files are on the gateway its profile's own override names, even in a
 *  window on this computer (a tile). The same path here is then another file. */
export async function chatRunsElsewhere(scope?: DesktopFsSessionScope): Promise<boolean> {
  const pinned = scope?.owner?.connectionId || scope?.owner?.profile ? scope.owner : null
  const chat = pinned ?? (scope?.sessionId ? sessionFileOwnerScope(scope.sessionId) : null)

  return !chat?.connectionId || chat.connectionId === LOCAL_CONNECTION_ID ? profileRunsElsewhere(chat?.profile) : false
}
