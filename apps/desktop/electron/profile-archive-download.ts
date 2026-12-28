import type { RegistryConnection } from './connection-registry'
import type { GatewayDownloader, GatewayFileConnection } from './gateway-download-router'
import type { GatewayFileSaveDeps, GatewayFileSaveResult } from './gateway-file-download'

// The gateway answers once the whole archive is staged, which takes minutes for a large agent (#170264).
export const PROFILE_EXPORT_TIMEOUT_MS = 30 * 60_000

const ARCHIVE_FILTERS = [{ extensions: ['tar.gz', 'tgz'], name: 'Hermes profile' }]

export interface ProfileArchiveRequest {
  connectionId?: unknown
  extraFiles?: unknown
  profile?: unknown
  title?: unknown
}

interface ProfileArchiveDeps {
  connections: () => Pick<RegistryConnection, 'id' | 'remoteProfile'>[]
  download: GatewayDownloader
  /** The name the backend an unpinned request reaches knows *profile* by, when it is another one. */
  backendProfile: (profile: string) => null | string | undefined
  /** `hermes:api`'s own dispatch, so the export is routed, signed and redialed like any other request. */
  send: (request: Record<string, unknown>) => Promise<GatewayFileSaveResult>
  showSaveDialog: GatewayFileSaveDeps['showSaveDialog']
}

/**
 * The `hermes:profile:downloadArchive` handler: ask where the archive goes, then stream it there from
 * the machine that owns the agent. The picked path stays in this process, so no gateway is ever told
 * to write to a path of this computer. Null when the user cancels.
 */
export function createProfileArchiveDownloader({
  backendProfile,
  connections,
  download,
  send,
  showSaveDialog
}: ProfileArchiveDeps) {
  return async (
    _event: unknown,
    request: ProfileArchiveRequest
  ): Promise<{ filename: string; path: string } | null> => {
    const profile = String(request?.profile ?? '').trim()

    if (!profile) {
      throw new Error('Missing profile name')
    }

    const connectionId = String(request.connectionId ?? '').trim() || undefined

    // A connection pinned to one remote agent lists it as `default`. The gateway exports whichever agent the
    // path names, so that name would save the host's own default agent.
    const pinned =
      profile === 'default'
        ? connections().find(connection => connection.id === connectionId)?.remoteProfile
        : undefined

    const filename = `${pinned || profile}.tar.gz`

    const picked = await showSaveDialog({
      defaultPath: filename,
      filters: ARCHIVE_FILTERS,
      title: String(request.title || 'Save')
    })

    if (picked.canceled || !picked.filePath) {
      return null
    }

    const name = pinned || (!connectionId && backendProfile(profile)) || profile
    const body = JSON.stringify({ extra_files: request.extraFiles ?? {} })

    await send({
      connectionId,
      method: 'POST',
      path: `/api/profiles/${encodeURIComponent(name)}/export/download`,
      profile,
      save: (connection: GatewayFileConnection, requestPath: string) =>
        download(
          connection,
          requestPath,
          { fallbackName: filename, suggested: filename },
          { showSaveDialog: async () => picked },
          { body, method: 'POST', timeoutMs: PROFILE_EXPORT_TIMEOUT_MS }
        )
    })

    return { filename, path: picked.filePath }
  }
}
