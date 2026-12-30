import { readDesktopFileDataUrl } from '@/lib/desktop-fs'
import { localPreviewTarget } from '@/lib/local-preview'
import {
  gatewayImageProxyDataUrl,
  isArtifactFilePath,
  isFileMediaPath,
  resolveMediaDisplaySrc
} from '@/lib/media'
import { sessionWorkspaceCwd } from '@/store/session-cwd'

import type { LibraryPick } from './library-attach'

interface ItemBytes {
  bytes: Uint8Array<ArrayBuffer>
  mime: string
}

function decodeDataUrl(dataUrl: string): ItemBytes {
  const comma = dataUrl.indexOf(',')

  if (!dataUrl.startsWith('data:') || comma < 0) {
    throw new Error('No file data')
  }

  const head = dataUrl.slice(5, comma)
  const body = dataUrl.slice(comma + 1)

  return {
    bytes: /;base64$/i.test(head)
      ? Uint8Array.from(atob(body), char => char.charCodeAt(0))
      : new TextEncoder().encode(decodeURIComponent(body)),
    mime: head.split(';')[0] ?? ''
  }
}

/** The item's bytes through the reads its preview already uses (same guard and size cap), pinned to
 *  the machine and profile that own its chat. */
export async function libraryItemBytes({ chat, item }: LibraryPick): Promise<ItemBytes> {
  // The chat's own connection, including an explicit `local`: a local chat's file is on this
  // machine even when the window is connected to a remote gateway, so dropping it would read
  // that gateway's file instead.
  const owner = { connectionId: chat?.connectionId, profile: chat?.profile ?? item.profile }

  if (isArtifactFilePath(item.value)) {
    // A transcript writes `./out/report.md` against the folder of the chat that wrote it; a chat
    // outside the list window keeps the relative path for its gateway to resolve against the
    // session's cwd.
    const path = /^\.\.?[\\/]/.test(item.value)
      ? (localPreviewTarget(item.value, sessionWorkspaceCwd(item.sessionId))?.path ?? item.value)
      : item.value
    const source = isFileMediaPath(path)
      ? await resolveMediaDisplaySrc(path, owner, item.sessionId, 'open', true)
      : // No loaded folder to resolve against here: the owner's gateway resolves the chat-relative
        // path against the session's cwd.
        await readDesktopFileDataUrl(path, { owner, sessionId: item.sessionId })

    return decodeDataUrl(source)
  }

  return decodeDataUrl(item.value.startsWith('data:') ? item.value : await gatewayImageProxyDataUrl(item.href, owner))
}
