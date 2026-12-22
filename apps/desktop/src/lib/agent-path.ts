import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { hermesApi } from '@/api/client'
import { type DesktopFsSessionScope, fsRoute, isDesktopFsRemoteMode } from '@/lib/desktop-fs'

/** Host path behind a docker agent's container path (`/workspace/x.md`), or null.
 *  Local mode reads through Electron, which can't see docker mounts; the local
 *  gateway maps them, per session, under its own read guards (#143098). Remote
 *  mode already reads through the gateway, which translates on its own. */
export async function resolveAgentHostPath(path: string, scope?: DesktopFsSessionScope): Promise<null | string> {
  if (!path.startsWith('/') || path.startsWith('//')) {
    return null
  }

  try {
    const { owner, sessionId } = fsRoute(scope)

    if (owner.connectionId ? owner.connectionId !== LOCAL_CONNECTION_ID : isDesktopFsRemoteMode()) {
      return null
    }

    const result = await hermesApi<{ mtimeMs?: number; path?: string }>({
      path: `/api/fs/stat?path=${encodeURIComponent(path)}${sessionId ? `&session_id=${encodeURIComponent(sessionId)}` : ''}`,
      ...owner
    })

    // An SSH workspace answers without `mtimeMs`: its path names a file on that machine.
    return result?.path && result.mtimeMs !== undefined && result.path !== path ? result.path : null
  } catch {
    return null
  }
}
