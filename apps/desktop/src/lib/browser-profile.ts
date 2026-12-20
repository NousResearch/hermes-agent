import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopDefaultProfileChange, DesktopProfileRoute } from '@/global'

import { requireBrowserConnection } from './browser-connection'
import type { BrowserSavedConnections } from './browser-saved-connections'
import {
  browserStartupProfileKey,
  parseProfileRoute,
  readBrowserStartupProfile,
  requireProfileRoute
} from './browser-startup-profile'
import { type BrowserBootstrap, browserFetchBlobResponse } from './browser-transport'
import { downloadBlob } from './download'

/** Raised when `/api/profiles/{name}/export/download` returns an HTML SPA fallback
 *  (e.g. an older gateway/proxy that does not implement the download endpoint). */
export class UnsupportedProfileExportRouteError extends Error {
  constructor(path: string) {
    super(`Hermes API returned HTML for ${path}`)
    this.name = 'UnsupportedProfileExportRouteError'
  }
}

interface BrowserProfileOptions {
  basePath: string
  bootstrap?: BrowserBootstrap
  bootstrapFor?: (connectionId?: null | string) => BrowserBootstrap
  currentProfile: () => string | null
  openWindow: (target: URL) => Promise<{ ok: true }>
  relays?: BrowserSavedConnections | null
}

function parseDispositionFilename(header: null | string, fallback: string): string {
  if (!header) {
    return fallback
  }

  const extended = header.match(/filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\r\n]+)/)
  const quoted = header.match(/filename\s*=\s*"([^"\r\n]+)"/)
  const bare = header.match(/filename\s*=\s*([^;\r\n]+)/)
  let raw = quoted?.[1] || bare?.[1]?.trim() || ''

  if (extended?.[1]) {
    try {
      raw = decodeURIComponent(extended[1].trim())
    } catch {
      raw = extended[1].trim()
    }
  }

  const basename = raw.split(/[\\/]/).filter(Boolean).pop()?.trim() || ''

  return basename || fallback
}

// A tab without `?profile=` boots on this origin's saved default, so a named
// profile — Default included — is always written out; only null clears it.
function setUrlProfile(url: URL, profile: string | null): void {
  if (profile) {
    url.searchParams.set('profile', profile)
  } else {
    url.searchParams.delete('profile')
  }
}

// Another tab's write reaches this one only as the stored value, so a rename
// marks the record it rewrites (browser-startup-profile.ts); any other write is
// a default someone chose.
function storedDefaultChange(value: null | string): DesktopDefaultProfileChange {
  try {
    return (JSON.parse(value ?? 'null') as null | { change?: unknown })?.change === 'renamed' ? 'renamed' : 'chosen'
  } catch {
    return 'chosen'
  }
}

export function createBrowserProfileBridge({
  basePath,
  bootstrap,
  bootstrapFor,
  currentProfile,
  openWindow,
  relays
}: BrowserProfileOptions): Pick<Window['hermesDesktop'], 'openWindow' | 'profile'> {
  // localStorage supplies origin isolation; the base path separates colocated servers.
  const storageKey = browserStartupProfileKey(basePath)
  const listeners = new Set<(route: DesktopProfileRoute | null, change?: DesktopDefaultProfileChange) => void>()

  const readDefault = (): DesktopProfileRoute | null => readBrowserStartupProfile(basePath)

  // A saved default is only usable while its saved connection still resolves
  // as a gateway here; tool-only rows are gateways' machines, not backends.
  const defaultRouteUsable = async (route: DesktopProfileRoute | null): Promise<boolean> => {
    if (!route || route.connectionId === null || route.connectionId === LOCAL_CONNECTION_ID) {
      return true
    }

    if (!relays) {
      return false
    }

    try {
      await relays.gateways()
    } catch {
      return false
    }

    return Boolean(relays.gateway(route.connectionId))
  }

  const effectiveDefault = async (): Promise<DesktopProfileRoute | null> => {
    const route = readDefault()
    return route && (await defaultRouteUsable(route)) ? route : null
  }

  const remember = async (profile: string | null) => {
    const selected = profile?.trim() || null
    const url = new URL(window.location.href)
    setUrlProfile(url, selected)
    // Keep react-router's entry state (idx/key/usr): only the URL changes.
    window.history.replaceState(window.history.state, '', `${url.pathname}${url.search}${url.hash}`)

    return { profile: selected }
  }

  const resolveBootstrap = (connectionId?: null | string): BrowserBootstrap => {
    if (!bootstrap) {
      throw new Error('Browser profile archive download requires a gateway session')
    }

    if (!connectionId) {
      return bootstrap
    }

    if (bootstrapFor) {
      return bootstrapFor(connectionId)
    }

    requireBrowserConnection(connectionId)

    return bootstrap
  }

  const downloadArchive = async (
    name: string,
    options?: { connectionId?: null | string; extraFiles?: Record<string, string> }
  ): Promise<{ filename: string }> => {
    const target = resolveBootstrap(options?.connectionId)
    const path = `/api/profiles/${encodeURIComponent(name)}/export/download`
    const { blob, response } = await browserFetchBlobResponse(
      target,
      {
        body: JSON.stringify({ extra_files: options?.extraFiles ?? {} }),
        headers: { 'Content-Type': 'application/json' },
        method: 'POST',
        path
      },
      {
        validateResponse: res => {
          if (/^text\/html\b/i.test(res.headers.get('content-type') || '')) {
            throw new UnsupportedProfileExportRouteError(path)
          }
        }
      }
    )

    const filename = parseDispositionFilename(response.headers.get('content-disposition'), `${name}.tar.gz`)
    downloadBlob(blob, filename)

    return { filename }
  }

  return {
    openWindow: async options => {
      const url = new URL(window.location.href)

      if (options === undefined) {
        setUrlProfile(url, currentProfile())
        url.searchParams.delete('connectionId')
        url.searchParams.delete('peer')
        url.searchParams.delete('profileWindow')
        url.searchParams.delete('win')
        url.searchParams.delete('watch')
        url.hash = '/'

        return openWindow(url)
      }

      const route = parseProfileRoute(options)
      const connectionId = route.connectionId?.trim() || ''

      if (connectionId && connectionId !== LOCAL_CONNECTION_ID) {
        if (!relays) {
          throw new Error(`No connection with id "${connectionId}"`)
        }

        // Check the cached registry synchronously first so a warm click keeps
        // user activation before window.open; fall back to a read when cold.
        if (!relays.gateway(connectionId)) {
          await relays.gateways()
        }

        if (!relays.gateway(connectionId)) {
          throw new Error(`No connection with id "${connectionId}"`)
        }

        setUrlProfile(url, route.profile)
        url.searchParams.set('connectionId', connectionId)
        url.searchParams.set('peer', '1')
        url.searchParams.set('profileWindow', '1')
        url.searchParams.delete('win')
        url.searchParams.delete('watch')
        url.hash = '/'

        return openWindow(url)
      }

      setUrlProfile(url, route.profile)
      url.searchParams.delete('connectionId')
      url.searchParams.delete('peer')
      url.searchParams.delete('profileWindow')
      url.searchParams.delete('win')
      url.searchParams.delete('watch')
      url.hash = '/'

      return openWindow(url)
    },
    profile: {
      ...(bootstrap ? { downloadArchive } : {}),
      get: async () => ({ profile: currentProfile() }),
      getDefault: async () => effectiveDefault(),
      setDefault: async value => {
        const route = requireProfileRoute(value)
        if (!(await defaultRouteUsable(route))) {
          throw new Error(`No connection with id "${route.connectionId}"`)
        }
        window.localStorage.setItem(storageKey, JSON.stringify(route))
        listeners.forEach(listener => listener(route, 'chosen'))

        return route
      },
      onDefaultChanged: callback => {
        listeners.add(callback)

        const onStorage = (event: StorageEvent) => {
          if (event.storageArea === window.localStorage && (event.key === storageKey || event.key === null)) {
            const route = readDefault()
            callback(route, route ? storedDefaultChange(event.newValue) : 'removed')
          }
        }

        window.addEventListener('storage', onStorage)

        return () => {
          listeners.delete(callback)
          window.removeEventListener('storage', onStorage)
        }
      },
      remember,
      set: async profile => {
        const result = await remember(profile)
        window.location.reload()

        return result
      }
    }
  }
}
