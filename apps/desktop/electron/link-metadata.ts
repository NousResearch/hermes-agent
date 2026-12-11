import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { app, BrowserWindow, net as electronNet, session } from 'electron'

import { type FaviconIo, resolveFavicon } from './favicon'
import { CURL_TITLE_WRITE_OUT, curlTitleTargetArgs, parseCurlTitleResponse } from './link-title-curl'
import {
  isSafeLinkMetadataTarget,
  isSafeTitleFetchTarget,
  literalTitleBlockReason,
  resolveTitleFetchTarget,
  sensitiveTitleQueryParam,
  type TitleFetchTarget
} from './link-title-guard'
import { canonicalTitleCacheKey, isFetchableHttpUrl } from './link-title-url'
import { isAuthWall, resolveLinkTitle } from './link-title-wall'
import { createLinkTitleWindow, guardLinkTitleSession, readLinkTitleWindowTitle } from './link-title-window'
import { metadataRequestOnce } from './metadata-http-hop'
import { fetchWithSafeRedirects } from './safe-http-redirects'
import { denyAllPermissions, installSessionPermissionPolicy } from './session-permission-policy'
import { decodeWebText } from './web-text-decoder'
import { hiddenWindowsChildOptions } from './windows-child-options'

// Link title resolution — curl (tier 1) → hidden BrowserWindow (tier 2).
const titleCache = new Map()
const titleInflight = new Map()
const TITLE_CACHE_LIMIT = 500
const TITLE_BYTE_BUDGET = 96 * 1024
const TITLE_TIMEOUT_MS = 5000
const TITLE_MAX_REDIRECTS = 3

// Browser-shaped UA — many bot-walled sites (GetYourGuide, Cloudflare-protected
// pages) refuse anything that doesn't look like a real Chrome.
const TITLE_USER_AGENT =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36'

const HTML_ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', '#39': "'" }

// Tier-2 renderer fallback config. Only invoked when curl came back with no
// usable title and no sign-in wall (electron/link-title-wall.ts) — keeps
// cold/CDN-cached pages on the cheap path.
const RENDER_TITLE_MAX_CONCURRENT = 2
const RENDER_TITLE_TIMEOUT_MS = 8000
const RENDER_TITLE_GRACE_MS = 700

// Resource types we cancel before the network even fires — keeps the hidden
// renderer fast and cuts third-party tracking noise.
const RENDER_TITLE_BLOCKED_RESOURCES = new Set([
  'cspReport',
  'font',
  'imageset',
  'media',
  'object',
  'ping',
  'stylesheet'
])

let linkTitleSession: Electron.Session | null = null
let renderTitleInFlight = 0
const renderTitleQueue: Array<{ resolve: (value: string) => void; url: string }> = []

function cacheTitle(key, title) {
  if (titleCache.size >= TITLE_CACHE_LIMIT) {
    titleCache.delete(titleCache.keys().next().value)
  }

  titleCache.set(key, title)
}

function decodeHtmlEntities(value) {
  return value
    .replace(/&(amp|lt|gt|quot|apos|nbsp|#39);/gi, (_, k) => HTML_ENTITIES[k.toLowerCase()] ?? '')
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => String.fromCodePoint(parseInt(hex, 16) || 32))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10) || 32))
}

function parseHtmlTitle(html) {
  const raw = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1]

  return raw ? decodeHtmlEntities(raw).replace(/\s+/g, ' ').trim() : ''
}

const URL_EFFECTIVE_TAIL_BYTES = 4096

// One curl request without --location. Redirects are followed manually so
// every hop is re-admitted by the destination guard before it is dialed
// (#126885); %{redirect_url} / %{http_code} say whether a hop happened.
// `target` is that admission: the hop dials the vetted DNS answer it carries
// (`--resolve`) or the proxy the guard saw, never a fresh lookup of its own.
function curlTitleRequest(
  url: string,
  remainingMs: number,
  target: TitleFetchTarget
): Promise<{ authWall: boolean; redirectUrl: string; statusCode: number; title: string }> {
  return new Promise(resolve => {
    const seconds = Math.max(1, Math.ceil(remainingMs / 1000))

    const args = [
      '--silent',
      '--show-error',
      '--max-time',
      String(seconds),
      '--connect-timeout',
      String(Math.min(4, seconds)),
      ...curlTitleTargetArgs(target),
      '--user-agent',
      TITLE_USER_AGENT,
      '--header',
      'Accept: text/html,application/xhtml+xml;q=0.9,*/*;q=0.5',
      '--header',
      'Accept-Language: en-US,en;q=0.7',
      '--header',
      'Accept-Encoding: identity',
      '--raw',
      // The URL is the guard's WHATWG serialization; curl must not re-read
      // `[..]`/`{..}` as globs (one link fanning into many GETs) or speak a
      // scheme the guard never admitted.
      '--globoff',
      '--proto',
      '=http,https',
      // Arrival URL and redirect hint, each on its own line after the body: a
      // sign-in wall is proven from where curl landed even when the page has
      // no markup id, and the redirect hint is what the manual ladder re-checks.
      '--write-out',
      CURL_TITLE_WRITE_OUT,
      url
    ]

    const child = spawn('curl', args, hiddenWindowsChildOptions({ stdio: ['ignore', 'pipe', 'ignore'] }))
    const chunks: Buffer[] = []
    // The last bytes of stdout, kept past the body budget so the `--write-out`
    // arrival URL survives a body larger than TITLE_BYTE_BUDGET.
    let tail = Buffer.alloc(0)
    let bytes = 0

    child.stdout?.on('data', chunk => {
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)
      tail = Buffer.concat([tail, buffer]).subarray(-URL_EFFECTIVE_TAIL_BYTES)

      if (bytes >= TITLE_BYTE_BUDGET) {
        return
      }

      const remaining = TITLE_BYTE_BUDGET - bytes
      const next = buffer.length > remaining ? buffer.subarray(0, remaining) : buffer
      chunks.push(next)
      bytes += next.length
    })

    child.on('error', () => resolve({ authWall: false, redirectUrl: '', statusCode: 0, title: '' }))
    child.on('close', () => {
      if (!chunks.length) {
        return resolve({ authWall: false, redirectUrl: '', statusCode: 0, title: '' })
      }

      // The trailer is inside `bodyWithTrailer` unless the budget cut it off;
      // then it is still present in the separately retained tail.
      const bodyWithTrailer = Buffer.concat(chunks)
      const { effectiveUrl, html, httpCode, redirectUrl } = parseCurlTitleResponse(bodyWithTrailer, tail)

      const title = parseHtmlTitle(html)

      // A sign-in wall answers the cookieless title partition, and tier 2 must
      // never load it: the wall asks the OS for a passkey.
      resolve({ authWall: isAuthWall({ body: html, effectiveUrl, title }), redirectUrl, statusCode: httpCode, title })
    })
  })
}

function fetchHtmlTitleWithCurl(rawUrl: string): Promise<{ authWall: boolean; refused?: boolean; title: string }> {
  // Manual redirect ladder (#126885): curl no longer follows Location itself,
  // so each next hop passes the destination guard — private, loopback,
  // link-local, CGNAT and metadata destinations get no GET even mid-chain.
  // A refused hop returns `refused` so the renderer tier never re-walks the
  // chain: Chromium would follow the redirect itself. One deadline covers the
  // whole chain, as `curl --location --max-time` did.
  return fetchWithSafeRedirects(rawUrl, curlTitleRequest, {
    admit: url => resolveTitleFetchTarget(url),
    maxRedirects: TITLE_MAX_REDIRECTS,
    timeoutMs: TITLE_TIMEOUT_MS
  }).then(({ refused, response }) => response ?? { authWall: false, refused, title: '' })
}

function getLinkTitleSession() {
  if (linkTitleSession || !app.isReady()) {
    return linkTitleSession
  }

  // The hidden window only reads a <title>; its pages never get a permission.
  linkTitleSession = installSessionPermissionPolicy(
    session.fromPartition('hermes:link-titles', { cache: false }),
    denyAllPermissions
  )
  linkTitleSession.webRequest.onBeforeRequest((details, callback) => {
    if (RENDER_TITLE_BLOCKED_RESOURCES.has(details.resourceType)) {
      return callback({ cancel: true })
    }

    // Literal private/metadata destinations and credential-bearing queries are
    // refused synchronously here too (#126885): this hook also sees the hidden
    // window's own redirects, which nothing else re-checks once loadURL runs.
    let blocked = false

    try {
      blocked = !!literalTitleBlockReason(new URL(details.url).hostname) || !!sensitiveTitleQueryParam(details.url)
    } catch {
      blocked = false
    }

    if (blocked) {
      return callback({ cancel: true })
    }

    // Names get the same DNS-backed verdict as the curl tier: a public-looking
    // host (or a redirect hop Chromium follows itself) that resolves into
    // private space is cancelled before Chromium dials it.
    void isSafeLinkMetadataTarget(details.url).then(
      allowed => callback({ cancel: !allowed }),
      () => callback({ cancel: true })
    )
  })
  guardLinkTitleSession(linkTitleSession)

  return linkTitleSession
}

function dequeueRenderTitle() {
  while (renderTitleInFlight < RENDER_TITLE_MAX_CONCURRENT && renderTitleQueue.length) {
    const item = renderTitleQueue.shift()
    if (!item) {
      break
    }
    renderTitleInFlight += 1
    runRenderTitleJob(item.url).then(title => {
      renderTitleInFlight -= 1
      item.resolve(title)
      dequeueRenderTitle()
    })
  }
}

function runRenderTitleJob(rawUrl): Promise<string> {
  return new Promise(resolve => {
    if (!app.isReady()) {
      return resolve('')
    }

    const partitionSession = getLinkTitleSession()

    if (!partitionSession) {
      return resolve('')
    }

    let settled = false
    let window: BrowserWindow | null = null
    let hardTimer: ReturnType<typeof setTimeout> | null = null
    let graceTimer: ReturnType<typeof setTimeout> | null = null

    const finish = title => {
      if (settled) {
        return
      }

      settled = true

      if (hardTimer) {
        clearTimeout(hardTimer)
      }

      if (graceTimer) {
        clearTimeout(graceTimer)
      }

      const value = (title || '').replace(/\s+/g, ' ').trim()

      try {
        if (window && !window.isDestroyed()) {
          window.destroy()
        }
      } catch {
        // BrowserWindow may already be torn down; ignore.
      }

      resolve(value)
    }

    let win: BrowserWindow
    try {
      win = createLinkTitleWindow(BrowserWindow, partitionSession)
      window = win
    } catch {
      return finish('')
    }

    const finishWithTitle = () => finish(readLinkTitleWindowTitle(win))

    const scheduleGrace = () => {
      if (graceTimer) {
        clearTimeout(graceTimer)
      }

      graceTimer = setTimeout(finishWithTitle, RENDER_TITLE_GRACE_MS)
    }

    hardTimer = setTimeout(finishWithTitle, RENDER_TITLE_TIMEOUT_MS)

    win.webContents.setUserAgent(TITLE_USER_AGENT)
    win.webContents.on('page-title-updated', scheduleGrace)
    win.webContents.on('did-finish-load', scheduleGrace)
    win.webContents.on('did-fail-load', (_event, _code, _desc, _validatedURL, isMainFrame) => {
      if (isMainFrame) {
        finish('')
      }
    })

    win
      .loadURL(rawUrl, {
        httpReferrer: 'https://www.google.com/',
        userAgent: TITLE_USER_AGENT
      })
      .catch(() => finish(''))
  })
}

function fetchHtmlTitleWithRenderer(rawUrl: string): Promise<string> {
  return new Promise(resolve => {
    renderTitleQueue.push({ resolve, url: rawUrl })
    dequeueRenderTitle()
  })
}

// Tier ladder (curl → hidden renderer) and its sign-in-wall rule live in
// electron/link-title-wall.ts; main.ts only supplies the two tiers' I/O.
function fetchLinkTitle(rawUrl) {
  const raw = String(rawUrl || '').trim()

  // Scheme gate (#93893): only absolute http(s) URLs enter the title
  // pipeline. Anything else — leaked `@url:` markup, placeholders, garbage —
  // must never reach curl or the hidden title window's loadURL(), where it
  // surfaces as a repeating `Failed to load URL: … ERR_NAME_NOT_RESOLVED`
  // loop. canonicalTitleCacheKey's '' return is the second layer of the same
  // guard; this check keeps non-URLs out even when a parseable-but-wrong
  // scheme (file:, mailto:) would still build a cache key.
  if (!isFetchableHttpUrl(raw)) {
    return Promise.resolve('')
  }

  // One canonical form for the guard, curl's argv, the cache key and the
  // hidden window (#126885): curl and WHATWG disagree on raw input such as
  // `http://1.1.1.1\@127.0.0.1/`, so nothing downstream may see the raw string.
  const url = new URL(raw).href

  // Credential-bearing queries (#126885): a title GET would consume the
  // one-time link (magic login, OAuth code, signed URL) just by rendering it.
  if (sensitiveTitleQueryParam(url)) {
    return Promise.resolve('')
  }

  const key = canonicalTitleCacheKey(url)

  if (!key) {
    return Promise.resolve('')
  }

  if (titleCache.has(key)) {
    return Promise.resolve(titleCache.get(key))
  }

  if (titleInflight.has(key)) {
    return Promise.resolve(titleInflight.get(key))
  }

  // Destination admission (#126885): the prefetch fires for links tool
  // payloads can inject, so private/loopback/link-local/CGNAT/metadata
  // targets are refused before curl or loadURL() dials anything. A refusal
  // is cached like a title so repeated links cost one lookup, not one DNS
  // resolution each.
  const pending = isSafeTitleFetchTarget(url).then(admitted => {
    if (!admitted) {
      cacheTitle(key, '')
      titleInflight.delete(key)

      return ''
    }

    return resolveLinkTitle({
      curl: () => fetchHtmlTitleWithCurl(url),
      renderer: () => fetchHtmlTitleWithRenderer(url),
      url
    }).then(clean => {
      cacheTitle(key, clean)
      titleInflight.delete(key)

      return clean
    })
  })

  titleInflight.set(key, pending)

  return pending
}

// ─── Favicon resolution ──────────────────────────────────────────────────────
// The ladder itself is electron/favicon.ts; this is its I/O, its cache, and
// the one rule that belongs to the app rather than the algorithm: one icon
// per host. A connector's mark doesn't vary by path, and hosting the cache on
// the host key means Linear's docs page and Linear's MCP endpoint cost one
// lookup between them.

const FAVICON_CACHE_PATH = path.join(app.getPath('userData'), 'favicon-cache.json')
const FAVICON_CACHE_LIMIT = 400
const FAVICON_TTL_MS = 30 * 24 * 60 * 60 * 1000
// A miss is cheap to re-check and expensive to be wrong about (a site that
// was behind a captcha yesterday has a logo today), so it expires fast.
const FAVICON_MISS_TTL_MS = 12 * 60 * 60 * 1000
const FAVICON_TIMEOUT_MS = 6000
const FAVICON_MAX_BYTES = 256 * 1024
const FAVICON_WRITE_DEBOUNCE_MS = 3000

let faviconCache: Map<string, { at: number; icon: string }> | null = null
let faviconWriteTimer: null | ReturnType<typeof setTimeout> = null
const faviconInflight = new Map<string, Promise<string>>()

function faviconCacheKey(rawUrl: string): string {
  try {
    return new URL(rawUrl).hostname.replace(/^www\./i, '').toLowerCase()
  } catch {
    return ''
  }
}

function loadFaviconCache(): Map<string, { at: number; icon: string }> {
  if (faviconCache) {
    return faviconCache
  }

  faviconCache = new Map()

  try {
    const raw = JSON.parse(fs.readFileSync(FAVICON_CACHE_PATH, 'utf8'))

    for (const [host, entry] of Object.entries(raw?.icons ?? {})) {
      const at = Number((entry as { at?: number })?.at)
      const icon = String((entry as { icon?: string })?.icon ?? '')

      if (Number.isFinite(at) && Date.now() - at < (icon ? FAVICON_TTL_MS : FAVICON_MISS_TTL_MS)) {
        faviconCache.set(host, { at, icon })
      }
    }
  } catch {
    // No cache yet, or it's unreadable — resolving again is the whole cost.
  }

  return faviconCache
}

function saveFaviconCacheSoon() {
  if (faviconWriteTimer) {
    return
  }

  faviconWriteTimer = setTimeout(() => {
    faviconWriteTimer = null

    try {
      const icons = Object.fromEntries(loadFaviconCache())

      fs.writeFileSync(FAVICON_CACHE_PATH, JSON.stringify({ icons }), 'utf8')
    } catch {
      // Cache is an optimization; failing to persist it costs one refetch.
    }
  }, FAVICON_WRITE_DEBOUNCE_MS)

  faviconWriteTimer.unref?.()
}

// One favicon GET, with every redirect hop re-admitted by the same destination
// policy as link titles. A page-declared icon or manifest URL, or a public
// URL answering 302 onto a private one, never reaches the network.
async function faviconFetch(url: string, accept: string, maxBytes: number, overflow: 'reject' | 'truncate') {
  const { response } = await fetchWithSafeRedirects(
    url,
    (hopUrl, remainingMs) =>
      metadataRequestOnce(options => electronNet.request(options), hopUrl, {
        // Same browser-shaped identity the title fetcher uses: a plain Electron
        // UA gets a challenge page from anything behind a bot wall.
        headers: { Accept: accept, 'Accept-Language': 'en-US,en;q=0.7', 'User-Agent': TITLE_USER_AGENT },
        maxBytes,
        overflow,
        timeoutMs: remainingMs
      }),
    {
      admit: async hopUrl => ((await isSafeLinkMetadataTarget(hopUrl)) ? true : null),
      maxRedirects: TITLE_MAX_REDIRECTS,
      timeoutMs: FAVICON_TIMEOUT_MS
    }
  )

  return response && response.statusCode >= 200 && response.statusCode < 300 ? response : null
}

const faviconIo: FaviconIo = {
  fetchImage: async url => {
    const response = await faviconFetch(
      url,
      'image/avif,image/webp,image/svg+xml,image/*;q=0.8,*/*;q=0.5',
      FAVICON_MAX_BYTES,
      'reject'
    )

    if (!response?.body?.byteLength) {
      return null
    }

    return { bytes: new Uint8Array(response.body), mime: response.contentType }
  },
  fetchText: async url => {
    const response = await faviconFetch(
      url,
      'text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.5',
      TITLE_BYTE_BUDGET * 2,
      'truncate'
    )

    if (!response?.body) {
      return ''
    }

    return decodeWebText(response.body, response.contentType)
  }
}

function resolveFaviconCached(rawUrl: string): Promise<string> {
  let pageUrl: string

  // The guard, the cache key and every hop use one WHATWG serialization (#126885).
  try {
    pageUrl = new URL(String(rawUrl || '').trim()).href
  } catch {
    return Promise.resolve('')
  }

  const key = faviconCacheKey(pageUrl)

  if (!key) {
    return Promise.resolve('')
  }

  const cache = loadFaviconCache()
  const hit = cache.get(key)

  if (hit && Date.now() - hit.at < (hit.icon ? FAVICON_TTL_MS : FAVICON_MISS_TTL_MS)) {
    return Promise.resolve(hit.icon)
  }

  const inflight = faviconInflight.get(key)

  if (inflight) {
    return inflight
  }

  const pending = resolveFavicon(pageUrl, faviconIo)
    .catch(() => '')
    .then(icon => {
      if (cache.size >= FAVICON_CACHE_LIMIT) {
        const oldest = cache.keys().next().value
        if (oldest !== undefined) {
          cache.delete(oldest)
        }
      }

      cache.set(key, { at: Date.now(), icon })
      saveFaviconCacheSoon()
      faviconInflight.delete(key)

      return icon
    })

  faviconInflight.set(key, pending)

  return pending
}

export { fetchLinkTitle, resolveFaviconCached }
