import { fileUrlToNativePath } from '@hermes/shared'

import type { HermesApiRequest } from '@/global'
import { translateNow } from '@/i18n'
import { requireBrowserConnection } from '@/lib/browser-connection'
import { fetchBrowserImage } from '@/lib/browser-image-download'
import {
  browserApi,
  type BrowserBootstrap,
  browserFetchBlob,
  endpointUrl,
  FILE_ENDPOINTS,
  fileEndpointUrl
} from '@/lib/browser-transport'
import { clickDownloadLink, downloadBlob, downloadFilename } from '@/lib/download'
import { notifyError } from '@/store/notifications'

function queryPath(route: string, values: Record<string, boolean | null | string | undefined>) {
  const query = new URLSearchParams()

  for (const [key, value] of Object.entries(values)) {
    if (value !== null && value !== undefined) {query.set(key, String(value))}
  }

  return `${route}?${query.toString()}`
}

/** Save a file an allow-listed gateway route serves from its own host (a backup archive). Those
 *  routes take no file ticket: a cookie session follows a plain link, a token session must send
 *  its header, so the body is fetched. */
async function saveExplicitDownload(
  bootstrap: BrowserBootstrap,
  payload: { downloadPath?: string; suggestedName?: string },
  profile: null | string
): Promise<boolean> {
  const path = String(payload.downloadPath)

  if (!path.startsWith('/api/ops/backup/download?')) {
    throw new Error('Unsupported gateway download route')
  }

  if (!bootstrap.token) {
    clickDownloadLink(endpointUrl(path, bootstrap.basePath, profile).href, payload.suggestedName ?? '')

    return true
  }

  downloadBlob(await browserFetchBlob(bootstrap, { path, profile }), payload.suggestedName || 'download')

  return true
}

interface BrowserFilesOptions {
  api: <T>(request: HermesApiRequest) => Promise<T>
  bootstrap: BrowserBootstrap
  currentProfile: () => string | null
  /** The bootstrap a file of *connectionId* is read through: a relayed gateway's, when the serving
   *  saved connection's (`browser-saved-connections.ts`). Absent: only the serving gateway's files. */
  bootstrapFor?: (connectionId?: null | string) => BrowserBootstrap
}

/** Server files reach the page through /api/fs reads and ticketed download/stream URLs. */
export function createBrowserFilesBridge({
  api,
  bootstrap,
  currentProfile,
  bootstrapFor
}: BrowserFilesOptions): Pick<
  Window['hermesDesktop'],
  | 'getGatewayFileStreamUrl'
  | 'readDir'
  | 'readFileDataUrl'
  | 'readFileDataUrlForAttach'
  | 'readFileText'
  | 'renamePath'
  | 'saveGatewayFile'
  | 'saveImageFromUrl'
> {
  const fsGet = <T>(route: string, path: string, extra?: Record<string, string | undefined>) =>
    api<T>({ path: queryPath(`/api/fs/${route}`, { ...extra, path }), profile: currentProfile() })

  const readDataUrl = async (path: string) => (await fsGet<{ dataUrl: string }>('read-data-url', path)).dataUrl

  // A payload's own connection when it names one, else the window's (*api* and *bootstrap* follow it).
  const owner = (connectionId?: null | string) => {
    if (!connectionId || !bootstrapFor) {
      requireBrowserConnection(connectionId)

      return { api, bootstrap }
    }

    const target = bootstrapFor(connectionId)

    return { api: <T>(request: HermesApiRequest) => browserApi<T>(target, request), bootstrap: target }
  }

  const downloadUrl = async (url: string, filename = '', imageName = '') => {
    const target = new URL(url, window.location.href)

    // Cross-origin anchors ignore download and navigate the current tab.
    // Fetch without Hermes credentials; CORS denial must not fall back to navigation.
    if (target.origin !== window.location.origin && !['blob:', 'data:'].includes(target.protocol)) {
      const image = await fetchBrowserImage(target)

      // A blob URL carries no name of its own; unnamed, the file saves as its UUID.
      downloadBlob(image, filename || downloadFilename(target.href, image.type, imageName))
    } else {
      // An empty name lets the server's Content-Disposition name gateway files.
      clickDownloadLink(target.href, filename || imageName)
    }

    return true
  }

  return {
    getGatewayFileStreamUrl: async payload => {
      const target = owner(payload.connectionId)

      // The gateway decodes an encoded separator into another path segment; stream only a
      // file: URL the shared parser reads, so the clip is the file its label names.
      if (/^file:/i.test(payload.path) && fileUrlToNativePath(payload.path) === null) {
        throw new Error(`${payload.path} does not name one file`)
      }

      return (
        await fileEndpointUrl(target.bootstrap, 'stream', {
          path: payload.path,
          profile: payload.profile ?? currentProfile(),
          session_id: payload.sessionId
        })
      ).href
    },
    readDir: (path: string) =>
      fsGet<Awaited<ReturnType<Window['hermesDesktop']['readDir']>>>('list', path),
    readFileDataUrl: readDataUrl,
    readFileDataUrlForAttach: readDataUrl,
    readFileText: (path: string, options?: { full?: boolean }) =>
      fsGet<Awaited<ReturnType<Window['hermesDesktop']['readFileText']>>>(
        'read-text',
        path,
        options?.full ? { full: '1' } : undefined
      ),
    renamePath: async (path: string, newName: string) => {
      const result = await api<{ ok?: boolean; path?: string }>({
        body: { name: newName, path },
        method: 'POST',
        path: '/api/fs/rename',
        profile: currentProfile()
      })

      return { path: result?.path || path }
    },
    saveGatewayFile: async payload => {
      const target = owner(payload.connectionId)

      if (payload.downloadPath) {
        return { saved: await saveExplicitDownload(target.bootstrap, payload, payload.profile ?? currentProfile()) }
      }

      const query = { path: payload.path, profile: payload.profile ?? currentProfile(), session_id: payload.sessionId }

      // Validate before handing the transfer to the browser so missing or
      // denied files surface in the chat without navigating away. HEAD keeps
      // large downloads out of renderer memory.
      await target.api({
        method: 'HEAD',
        path: queryPath(FILE_ENDPOINTS.download, { path: query.path, session_id: query.session_id }),
        profile: query.profile
      })

      return {
        saved: await downloadUrl(
          (await fileEndpointUrl(target.bootstrap, 'download', query)).href,
          payload.suggestedName
        )
      }
    },
    saveImageFromUrl: async payload => {
      const { url, suggestedName } = typeof payload === 'string' ? { url: payload, suggestedName: undefined } : payload

      try {
        return await downloadUrl(url, '', suggestedName)
      } catch (error) {
        // Context-menu consumers fire and forget; surface failures here.
        notifyError(error, translateNow('fileMenu.downloadFailed'))

        return false
      }
    }
  }
}
