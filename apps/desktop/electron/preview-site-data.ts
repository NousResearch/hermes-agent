/**
 * Per-site data in the in-app Browser tab: what one site has stored in a profile's preview jar, and
 * clearing just that site (cookies plus its origin storage) without touching another site or another
 * profile's jar.
 *
 * Two kinds of sign-in live in a jar and the user needs to tell them apart: cookies imported from the
 * real browser profile (recorded by identity in `preview-signins.json`) and ones the user established by
 * signing in inside the Browser tab. Saved logins in the credential vault are neither; they live in the
 * backend and are never touched here. A cleared site can be kept out of later real-profile imports with a
 * per-profile exclusion list, so a re-import does not quietly sign it back in.
 *
 * Type-only imports from `preview-signins` keep this module free of a runtime cycle: that module imports
 * the exclusion store from here to filter its imports.
 */
import fs from 'node:fs'
import path from 'node:path'

import type { Session } from 'electron'

import type { CookieIdentity, PreviewSigninsRecord } from './preview-signins'

export const PREVIEW_SITE_EXCLUSIONS_FILE = 'preview-signins-excluded.json'

/** Origin storage a site can leave behind besides cookies (Electron's `clearStorageData` names). */
const ORIGIN_STORAGES = ['cachestorage', 'filesystem', 'indexdb', 'localstorage', 'serviceworkers', 'shadercache'] as const

export interface SiteDataSummary {
  /** The site's host as the user reads it in the address bar; empty when the page has none. */
  host: string
  cookies: number
  /** How many of `cookies` came from the real-profile import (value unchanged since). */
  imported: number
  /** Kept out of future real-profile imports for this profile. */
  excluded: boolean
}

export interface SiteDataClearResult {
  host: string
  cleared: number
  excluded: boolean
}

/** The page's host, lowercased, or '' for an address that has no site (about:blank, file:, junk). */
export function siteHost(url: string): string {
  try {
    const parsed = new URL(url)

    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.hostname.toLowerCase() : ''
  } catch {
    return ''
  }
}

/**
 * True when a cookie on `cookieDomain` is part of the site `host`: a cookie the page can read (its domain is
 * the host or a parent of it) or one a subdomain of the host set. A sibling host under the same parent is a
 * different site unless the cookie was scoped to that shared parent.
 */
export function cookieBelongsToSite(cookieDomain: string, host: string): boolean {
  const domain = cookieDomain.replace(/^\./, '').toLowerCase()
  const site = host.toLowerCase()

  if (!domain || !site) {
    return false
  }

  return domain === site || site.endsWith(`.${domain}`) || domain.endsWith(`.${site}`)
}

type ExclusionFile = Record<string, string[]>

/** Per-profile hosts the user kept out of real-profile imports. No cookie data, hosts only. */
export class PreviewSiteExclusions {
  constructor(private readonly file: string) {}

  read(): ExclusionFile {
    try {
      const parsed = JSON.parse(fs.readFileSync(this.file, 'utf8'))

      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
    } catch {
      return {}
    }
  }

  hosts(profile: string): string[] {
    const list = this.read()[profile]

    return Array.isArray(list) ? list.filter(host => typeof host === 'string') : []
  }

  isExcluded(profile: string, host: string): boolean {
    return Boolean(host) && this.hosts(profile).includes(host)
  }

  set(profile: string, host: string, excluded: boolean): void {
    if (!host) {
      return
    }

    const rest = this.hosts(profile).filter(h => h !== host)
    const next = excluded ? [...rest, host] : rest
    const { [profile]: _old, ...others } = this.read()
    this.write(next.length ? { ...others, [profile]: next } : others)
  }

  /** Rename: carry the old profile's list to the new key. Delete: pass `to` = null. */
  move(from: string, to: null | string): void {
    const record = this.read()

    if (!(from in record)) {
      return
    }

    const { [from]: moved, ...rest } = record
    const merged = to ? [...new Set([...(Array.isArray(rest[to]) ? rest[to] : []), ...(moved ?? [])])] : []
    this.write(to ? { ...rest, [to]: merged } : rest)
  }

  private write(next: ExclusionFile): void {
    fs.mkdirSync(path.dirname(this.file), { recursive: true })
    const tmp = `${this.file}.tmp`
    fs.writeFileSync(tmp, JSON.stringify(next), { encoding: 'utf8', mode: 0o600 })
    fs.renameSync(tmp, this.file)
  }
}

/** True when a cookie a real-profile export returned belongs to a site this profile excluded. */
export function isExcludedCookie(domain: string, excludedHosts: string[]): boolean {
  return excludedHosts.some(host => cookieBelongsToSite(domain, host))
}

const identityHost = (id: CookieIdentity) => (id.domain || siteHost(id.url)).replace(/^\./, '')

async function siteCookies(jar: Session, host: string): Promise<Electron.Cookie[]> {
  const all = await jar.cookies.get({})

  return all.filter(cookie => cookieBelongsToSite(String(cookie.domain ?? ''), host))
}

export async function inspectSiteData(
  jar: Session,
  record: PreviewSigninsRecord,
  exclusions: PreviewSiteExclusions,
  profile: string,
  url: string
): Promise<SiteDataSummary> {
  const host = siteHost(url)

  if (!host) {
    return { host: '', cookies: 0, imported: 0, excluded: false }
  }

  const cookies = await siteCookies(jar, host)
  const claims = (record.read()[profile] ?? []).filter(id => cookieBelongsToSite(identityHost(id), host))
  const names = new Set(cookies.map(cookie => `${String(cookie.domain ?? '').replace(/^\./, '')}\u0000${cookie.name}`))
  const imported = claims.filter(id => names.has(`${identityHost(id)}\u0000${id.name}`)).length

  return { host, cookies: cookies.length, imported, excluded: exclusions.isExcluded(profile, host) }
}

/**
 * Remove every cookie of the site from this profile's jar, clear the site's origin storage, and drop the
 * import record's claims on the removed cookies (they are gone, so a later consent-off has nothing to
 * remove). Another site's cookies and every other profile's jar are untouched.
 */
export async function clearSiteData(
  jar: Session,
  record: PreviewSigninsRecord,
  exclusions: PreviewSiteExclusions,
  profile: string,
  url: string,
  exclude: boolean
): Promise<SiteDataClearResult> {
  const host = siteHost(url)

  if (!host) {
    return { host: '', cleared: 0, excluded: false }
  }

  let cleared = 0

  for (const cookie of await siteCookies(jar, host)) {
    const domain = String(cookie.domain ?? '').replace(/^\./, '')
    const cookieUrl = `${cookie.secure ? 'https' : 'http'}://${domain}${cookie.path || '/'}`

    await jar.cookies.remove(cookieUrl, cookie.name)
    cleared += 1
  }

  // Storage is keyed by full origin (port included): the page's own origin, plus the host on the default
  // ports, which is where a site's other pages usually keep theirs.
  for (const origin of new Set([new URL(url).origin, `http://${host}`, `https://${host}`])) {
    await jar.clearStorageData({ origin, storages: [...ORIGIN_STORAGES] })
  }

  const current = record.read()
  const claims = Array.isArray(current[profile]) ? current[profile] : []
  const kept = claims.filter(id => !cookieBelongsToSite(identityHost(id), host))

  if (kept.length !== claims.length) {
    record.write({ ...current, [profile]: kept })
  }

  exclusions.set(profile, host, exclude)

  return { host, cleared, excluded: exclude }
}
