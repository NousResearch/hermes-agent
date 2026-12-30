import { gatewayImageProxyDataUrl, isArtifactFilePath, resolveMediaDisplaySrc } from '@/lib/media'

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
  const connectionId = chat && chat.connectionId !== 'local' ? chat.connectionId : undefined
  const owner = { connectionId, profile: chat?.profile ?? item.profile }

  if (isArtifactFilePath(item.value)) {
    return decodeDataUrl(await resolveMediaDisplaySrc(item.value, owner, item.sessionId, 'open', true))
  }

  return decodeDataUrl(item.value.startsWith('data:') ? item.value : await gatewayImageProxyDataUrl(item.href, owner))
}
