/**
 * The site icon of an in-app Browser page, for its tab.
 *
 * Only addresses the page itself names are asked for, with the page's own
 * session, so the site sees nothing it would not see from the page. The window
 * gets the bytes, never the address.
 */

import { net, type WebContents } from 'electron'

import { parseHttp, shownOrigin } from './preview-guest-page'

const MAX_BYTES = 256 * 1024
const MAX_REDIRECTS = 5
const MAX_TRIES = 8
const TIMEOUT_MS = 10_000

export interface PageIconEvent {
  /** A `data:` address, or null when the page has none that can be shown. */
  icon: null | string
  webContentsId: number
}

const isSmallDataImage = (url: string) => /^data:image\//i.test(url) && url.length <= MAX_BYTES

/** The picture at a web address, asked for as the page would: its cookies, and redirects within the web only. */
function fetchIcon({ session }: WebContents, url: string): Promise<null | string> {
  const { promise, resolve } = Promise.withResolvers<null | string>()
  const request = net.request({ credentials: 'include', redirect: 'manual', session, url })
  let redirects = 0

  const finish = (icon: null | string) => {
    clearTimeout(timer)
    resolve(icon)
    // Whatever is still on its way is not wanted.
    request.abort()
  }

  const timer = setTimeout(finish, TIMEOUT_MS, null)
  request.on('error', () => finish(null))
  request.on('redirect', (_status, _method, to) =>
    parseHttp(to) && redirects++ < MAX_REDIRECTS ? request.followRedirect() : finish(null)
  )
  request.on('response', response => {
    // The site broke off in the middle of the picture.
    response.on('error', () => finish(null))
    const type = [response.headers['content-type']].flat()[0]?.split(';')[0].trim() ?? ''
    const chunks: Buffer[] = []
    let size = 0

    if (response.statusCode !== 200 || !/^image\/[\w.+-]+$/i.test(type)) {
      finish(null)

      return
    }

    response.on('data', chunk => {
      size += chunk.length

      if (size > MAX_BYTES) {
        finish(null)
      } else {
        chunks.push(chunk)
      }
    })
    response.on('end', () => finish(size ? `data:${type};base64,${Buffer.concat(chunks).toString('base64')}` : null))
  })
  request.end()

  return promise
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
      if (parseHttp(url) && !tried.has(url) && tried.size < MAX_TRIES) {
        tried.set(url, fetchIcon(guest, url))
      }

      icon = isSmallDataImage(url) ? url : ((await tried.get(url)) ?? null)

      if (icon) {
        break
      }
    }

    if (turn === latest) {
      show(icon)
    }
  })
}
