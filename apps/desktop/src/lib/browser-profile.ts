import type { DesktopProfileRoute } from '@/global'

import { requireBrowserConnection } from './browser-connection'
import { webappSignInRequired } from './browser-launch-session'
import { browserStartupProfileKey, readBrowserStartupProfile, requireProfileRoute } from './browser-startup-profile'
import {
  BrowserApiError,
  type BrowserBootstrap,
  BrowserReauthRequiredError,
  endpointUrl,
  navigateToBrowserLogin
} from './browser-transport'
import { downloadBlob } from './download'

const SESSION_HEADER = 'X-Hermes-Session-Token'

interface BrowserProfileOptions {
  basePath: string
  bootstrap?: BrowserBootstrap
  bootstrapFor?: (connectionId?: null | string) => BrowserBootstrap
  currentProfile: () => string | null
  openWindow: (target: URL) => Promise<{ ok: true }>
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

function parseReauthError(
  bootstrap: BrowserBootstrap,
  response: Response,
  text: string
): BrowserReauthRequiredError | null {
  if (!bootstrap.authRequired || response.status !== 401) {
    return null
  }

  let payload: { detail?: unknown; error?: unknown; login_url?: unknown } = {}

  try {
    payload = JSON.parse(text) as typeof payload
  } catch {
    return null
  }

  if (
    !['session_expired', 'unauthenticated'].includes(String(payload.error || '')) ||
    typeof payload.login_url !== 'string'
  ) {
    return null
  }

  let target: URL

  try {
    target = new URL(payload.login_url, window.location.origin)
  } catch {
    return null
  }

  if (target.origin !== window.location.origin) {
    return null
  }

  return new BrowserReauthRequiredError(
    `${String(payload.error)}: ${String(payload.detail || 'Unauthorized')}`,
    target.href
  )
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

export function createBrowserProfileBridge({
  basePath,
  bootstrap,
  bootstrapFor,
  currentProfile,
  openWindow
}: BrowserProfileOptions): Pick<Window['hermesDesktop'], 'openWindow' | 'profile'> {
  // localStorage supplies origin isolation; the base path separates colocated servers.
  const storageKey = browserStartupProfileKey(basePath)
  const listeners = new Set<(route: DesktopProfileRoute | null) => void>()

  const readDefault = (): DesktopProfileRoute | null => readBrowserStartupProfile(basePath)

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

    if (!target.authRequired && !target.token) {
      throw webappSignInRequired()
    }

    const path = `/api/profiles/${encodeURIComponent(name)}/export/download`
    const headers = new Headers({ 'Content-Type': 'application/json' })

    if (target.token) {
      headers.set(SESSION_HEADER, target.token)
    }

    const response = await fetch(endpointUrl(path, target.basePath), {
      body: JSON.stringify({ extra_files: options?.extraFiles ?? {} }),
      credentials: 'same-origin',
      headers,
      method: 'POST'
    })

    if (!response.ok) {
      const text = await response.text()

      if (!target.authRequired && response.status === 401) {
        throw webappSignInRequired()
      }

      const authError = parseReauthError(target, response, text)

      if (authError) {
        navigateToBrowserLogin(authError)
        throw authError
      }

      throw new BrowserApiError(response.status, text, response.statusText)
    }

    const contentType = response.headers.get('content-type') || ''

    if (/^text\/html\b/i.test(contentType)) {
      throw new Error(`Hermes API returned HTML for ${path}`)
    }

    const filename = parseDispositionFilename(response.headers.get('content-disposition'), `${name}.tar.gz`)
    downloadBlob(await response.blob(), filename)

    return { filename }
  }

  return {
    openWindow: async options => {
      const url = new URL(window.location.href)
      setUrlProfile(url, options === undefined ? currentProfile() : requireProfileRoute(options).profile)

      url.searchParams.delete('win')
      url.searchParams.delete('watch')
      url.hash = '/'

      return openWindow(url)
    },
    profile: {
      ...(bootstrap ? { downloadArchive } : {}),
      get: async () => ({ profile: currentProfile() }),
      getDefault: async () => readDefault(),
      setDefault: async value => {
        const route = requireProfileRoute(value)
        window.localStorage.setItem(storageKey, JSON.stringify(route))
        listeners.forEach(listener => listener(route))

        return route
      },
      onDefaultChanged: callback => {
        listeners.add(callback)

        const onStorage = (event: StorageEvent) => {
          if (event.storageArea === window.localStorage && (event.key === storageKey || event.key === null)) {
            callback(readDefault())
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
