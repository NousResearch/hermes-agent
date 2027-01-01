import { fileUrlToNativePath } from '@hermes/shared'

import {
  downloadGatewayMediaFile,
  type GatewayFileOrigin,
  isArtifactFilePath,
  isRemoteGateway,
  mediaExternalUrl,
  resolveMediaDisplaySrc
} from '@/lib/media'
import { notifyError } from '@/store/notifications'

/** What Hermes made, as the gateway sorts it (hermes_cli/library_items.py). */
export type ArtifactKind = 'image' | 'video' | 'document' | 'file'
/** The Library's tabs: everything, hosted artifacts, then one per kind of file. */
export type ArtifactFilter = 'all' | 'artifact' | 'media' | 'document' | 'other'
export const ARTIFACT_FILTERS: readonly ArtifactFilter[] = ['all', 'artifact', 'media', 'document', 'other']
/** The tab that lists each kind: images and videos share one. */
export const FILTER_OF_KIND: Record<ArtifactKind, Exclude<ArtifactFilter, 'all' | 'artifact'>> = {
  image: 'media',
  video: 'media',
  document: 'document',
  file: 'other'
}

export interface ArtifactRecord {
  id: string
  kind: ArtifactKind
  value: string
  href: string
  label: string
  sessionId: string
  profile?: string
  sessionTitle: string
  timestamp: number
  /** The transcript row that made or delivered it. */
  messageId?: number
  /** An agent on another machine put this file on the user's computer (`lib/local-file.ts`). */
  onUserDevice?: boolean
  /** Not on the gateway's disk: deleted, or made in a container or on another machine. */
  missing?: boolean
}

function isWindowsPath(value: string): boolean {
  return /^[A-Za-z]:[\\/]/.test(value) || value.startsWith('\\\\')
}

export function artifactHref(value: string, profile?: string, sessionId?: string): string {
  if (value.startsWith('http://') || value.startsWith('https://') || value.startsWith('data:')) {
    return value
  }

  if (value.startsWith('file://') || value.startsWith('/') || isWindowsPath(value)) {
    return mediaExternalUrl(value, profile ? { profile } : undefined, sessionId)
  }

  return value
}

export async function artifactImageSrc(value: string, profile?: string, sessionId?: string): Promise<string> {
  // Delegate the whole local/remote ladder to the shared media resolver:
  // inline (http/data) stays as-is, remote gateway goes through the
  // authenticated fs bridge, local desktop through the Electron
  // readFileDataUrl, and bare non-path link values fall through untouched.
  // Reimplementing that ladder here would drift from resolveMediaDisplaySrc
  // and regress one of its legs (#83380).
  return resolveMediaDisplaySrc(value, profile ? { profile } : undefined, sessionId, 'automatic', true)
}

export function artifactLabel(value: string): string {
  // `new URL('C:\\x\\y.png')` parses `c:` as a scheme and keeps the
  // backslashes in pathname, so a Windows path would label as `\x\y.png`.
  if (isWindowsPath(value)) {
    return value.split(/[\\/]/).filter(Boolean).pop() || value
  }

  try {
    const url = new URL(value)
    const item = url.pathname.split('/').filter(Boolean).pop()

    return item || value
  } catch {
    const parts = value.split(/[\\/]/).filter(Boolean)

    return parts.pop() || value
  }
}

/** The file a record names, whatever its spelling: `file://` URLs, doubled slashes and `.`/`..`
 *  segments resolve, and Windows paths compare without case or slash direction. Web links and
 *  unresolvable (`~`, relative) paths stay as written. The Library lists one row per identity. */
export function artifactIdentity(value: string): string {
  // `file://host/share/x` keeps its server: it is the UNC path `\\host\share\x`.
  const path = /^file:\/\//i.test(value) ? fileUrlToNativePath(value) : value

  if (path === null) {
    return value
  }

  const windows = isWindowsPath(path)

  if (!windows && !path.startsWith('/')) {
    return path
  }

  const [root = '', ...rest] = (windows ? path.replace(/\\/g, '/') : path).split('/')
  const parts: string[] = []

  for (const part of rest) {
    if (part === '..') {
      parts.pop()
    } else if (part && part !== '.') {
      parts.push(part)
    }
  }

  // A UNC share (`\\host\share`) keeps its leading double slash.
  const resolved = `${path.startsWith('\\\\') ? '/' : ''}${root}/${parts.join('/')}`

  return windows ? resolved.toLowerCase() : resolved
}

/** Page numbers to show for `page` of `pageCount`: all of them up to seven, else the first, the
 *  last and the current one's neighbours, with gaps between. */
export function paginationItems(page: number, pageCount: number): Array<number | 'ellipsis'> {
  if (pageCount <= 7) {
    return Array.from({ length: pageCount }, (_, index) => index + 1)
  }

  const pages: Array<number | 'ellipsis'> = [1]
  const start = Math.max(2, page - 1)
  const end = Math.min(pageCount - 1, page + 1)

  if (start > 2) {
    pages.push('ellipsis')
  }

  for (let nextPage = start; nextPage <= end; nextPage += 1) {
    pages.push(nextPage)
  }

  if (end < pageCount - 1) {
    pages.push('ellipsis')
  }

  pages.push(pageCount)

  return pages
}

/** Open a file or link record (classic's Artifacts page and the redesign's Library). */
export async function openArtifactRecord(
  artifact: ArtifactRecord,
  origin: GatewayFileOrigin,
  failedLabel: string
): Promise<void> {
  try {
    // A gateway-local file resolves to file:// in remote mode (the file
    // lives on the gateway, not this disk). Opening that locally fails —
    // and an OAuth remote connection has no query token to build a download
    // URL. Fetch the bytes over the authenticated fs bridge instead.
    // Tilde/relative hrefs have no file URL form. Keep them gateway-owned:
    // expanding them on the client would target the wrong home or cwd.
    if (isRemoteGateway() && isArtifactFilePath(artifact.value)) {
      await downloadGatewayMediaFile(artifact.value, origin)

      return
    }

    if (window.hermesDesktop?.openExternal) {
      await window.hermesDesktop.openExternal(artifact.href)
    } else {
      window.open(artifact.href, '_blank', 'noopener,noreferrer')
    }
  } catch (err) {
    notifyError(err, failedLabel)
  }
}
