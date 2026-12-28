import { isRootedPosixPath, LOCAL_CONNECTION_ID } from '@hermes/shared'

import { connectionScoped, hermesApi } from '@/api/client'
import { activeConnection } from '@/api/plugins'
import { type DesktopFsSessionScope, fsRoute, isDesktopFsRemoteMode } from '@/lib/desktop-fs'

/** Host path behind a docker agent's container path (`/workspace/x.md`), or null.
 *  Local mode reads through Electron, which can't see docker mounts; the local
 *  gateway maps them, per session, under its own read guards (#143098). Remote
 *  mode already reads through the gateway, which translates on its own.
 *  With no known owning chat the file stays missing: another profile's sandbox
 *  may hold a different file at the same container path. */
export async function resolveAgentHostPath(path: string, scope?: DesktopFsSessionScope): Promise<null | string> {
  if (!isRootedPosixPath(path)) {
    return null
  }

  try {
    const { owner, sessionId } = fsRoute(scope)

    if (!sessionId || (owner.connectionId ? owner.connectionId !== LOCAL_CONNECTION_ID : isDesktopFsRemoteMode())) {
      return null
    }

    // A profile can follow its own SSH/URL/cloud override, or a remote primary, so ask Electron which
    // backend this request reaches: a remote one answers with a path on that machine.
    const route = { ...connectionScoped(), ...owner }
    const backend = await activeConnection({ connectionId: route.connectionId ?? null, profile: route.profile ?? null })

    if (backend.mode === 'remote') {
      return null
    }

    const result = await hermesApi<{ mtimeMs?: number; path?: string }>({
      path: `/api/fs/stat?path=${encodeURIComponent(path)}&session_id=${encodeURIComponent(sessionId)}`,
      ...route
    })

    // An SSH workspace answers without `mtimeMs`: its path names a file on that machine.
    return result?.path && result.mtimeMs !== undefined && result.path !== path ? result.path : null
  } catch {
    return null
  }
}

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
