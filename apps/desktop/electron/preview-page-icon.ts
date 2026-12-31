/**
 * The site icon of an in-app Browser page, for its tab.
 *
 * Only addresses the page itself names are asked for, with the page's own
 * session, so the site sees nothing it would not see from the page. The window
 * gets the bytes, never the address.
 */

import type { WebContents } from 'electron'

import { parseHttp, shownOrigin } from './preview-guest-page'

const MAX_BYTES = 256 * 1024
const MAX_TRIES = 8
const TIMEOUT_MS = 10_000

export interface PageIconEvent {
  /** A `data:` address, or null when the page has none that can be shown. */
  icon: null | string
  webContentsId: number
}

async function readIcon({ session }: WebContents, url: string): Promise<null | string> {
  if (/^data:image\//i.test(url)) {
    return url.length <= MAX_BYTES ? url : null
  }

  if (!parseHttp(url)) {
    return null
  }

  const cancel = new AbortController()

  try {
    const response = await session.fetch(url, { signal: AbortSignal.any([cancel.signal, AbortSignal.timeout(TIMEOUT_MS)]) })
    const type = response.headers.get('content-type')?.split(';')[0].trim() ?? ''

    // Chromium follows no redirect to a file; an app scheme is refused here.
    if (!parseHttp(response.url) || !response.ok || !response.body || !/^image\/[\w.+-]+$/i.test(type)) {
      return null
    }

    const chunks: Uint8Array[] = []
    let size = 0

    for await (const chunk of response.body as unknown as AsyncIterable<Uint8Array>) {
      size += chunk.length

      if (size > MAX_BYTES) {
        return null
      }

      chunks.push(chunk)
    }

    return size ? `data:${type};base64,${Buffer.concat(chunks).toString('base64')}` : null
  } catch {
    return null
  } finally {
    // Whatever is still on its way is not wanted.
    cancel.abort()
  }
}

export function watchPreviewPageIcon(guest: WebContents): void {
  let latest = 0
  // One try per address on a page, and an end to it for a page that keeps naming new ones.
  const tried = new Map<string, Promise<null | string>>()
  let origin: string | undefined

  const show = (icon: null | string) =>
    guest.isDestroyed() ||
    guest.hostWebContents?.send('hermes:preview-page-icon', { icon, webContentsId: guest.id } satisfies PageIconEvent)

  // The next page of a site keeps the icon until its own is there; another site starts without one.
  guest.on('did-navigate', () => {
    latest++
    tried.clear()

    if (shownOrigin(guest) !== origin) {
      origin = shownOrigin(guest)
      show(null)
    }
  })

  guest.on('page-favicon-updated', async (_event, urls) => {
    const turn = ++latest
    let icon: null | string = null

    for (const url of urls) {
      const isFetched = Boolean(parseHttp(url))

      if (isFetched && !tried.has(url) && tried.size < MAX_TRIES) {
        tried.set(url, readIcon(guest, url))
      }

      icon = (await (isFetched ? tried.get(url) : readIcon(guest, url))) ?? null

      if (icon) {
        break
      }
    }

    if (turn === latest) {
      show(icon)
    }
  })
}
