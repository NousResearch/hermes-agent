import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection, HermesConnection } from '@/global'
import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $firstTimeSplashPlace } from '@/store/first-time-splash'
import { $connection } from '@/store/session'
import { $webAppNudgeDismissed, cloudWebAppUrl, WEB_APP_NUDGE_DISMISSED_KEY, webAppUrl } from '@/store/web-app-nudge'
import { ThemeProvider } from '@/themes/context'

import { firstTimeCopy } from './first-time-copy'
import { FirstTimeSplash } from './first-time-splash'

const copy = firstTimeCopy('en').splash
const CLOUD = 'https://atlas.agents.nousresearch.com'

function live(patch: Partial<HermesConnection>): HermesConnection {
  return {
    baseUrl: 'http://127.0.0.1:9119',
    mode: 'local',
    token: '',
    wsUrl: '',
    logs: [],
    ...patch
  } as HermesConnection
}

function entry(patch: Partial<DesktopRegistryConnection> & Pick<DesktopRegistryConnection, 'id' | 'kind'>) {
  return { label: patch.id, tokenSet: false, tokenPreview: null, ...patch } as DesktopRegistryConnection
}

function registry(connections: DesktopRegistryConnection[], extra: Partial<DesktopConnectionsRegistry> = {}) {
  return { version: 2, primary: 'local', secureTokenStorage: true, connections, ...extra } as DesktopConnectionsRegistry
}

const LOCAL = entry({ id: 'local', kind: 'local' })
const SSH = entry({ host: 'box', id: 'ssh', kind: 'ssh' })

function renderSplash() {
  return render(
    <ThemeProvider>
      <MemoryRouter>
        <FirstTimeSplash reopened={false} />
      </MemoryRouter>
    </ThemeProvider>
  )
}

const nudge = () => screen.queryByRole('complementary', { name: copy.webApp.title })

let openExternal: ReturnType<typeof vi.fn>

beforeEach(() => {
  window.localStorage.clear()
  delete window.document.documentElement.dataset.hermesDesktopHost
  openExternal = vi.fn(() => Promise.resolve())
  vi.stubGlobal('hermesDesktop', { openExternal })
  $webAppNudgeDismissed.set(false)
  $firstTimeSplashPlace.set(null)
  $connection.set(live({}))
  $connectionsRegistry.set(registry([LOCAL]))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

describe('which cloud machine the nudge opens', () => {
  it('takes the live cloud connection first, by its kind or its Hermes Cloud host', () => {
    expect(
      cloudWebAppUrl(live({ baseUrl: 'https://my.box.example/', mode: 'remote', remoteKind: 'cloud' }), null)
    ).toBe('https://my.box.example')
    expect(cloudWebAppUrl(live({ baseUrl: `${CLOUD}/`, mode: 'remote', remoteKind: 'url' }), null)).toBe(CLOUD)
  })

  it('falls back to a saved cloud machine: the primary, then the last used, then the first', () => {
    const a = entry({ id: 'a', kind: 'cloud', url: 'https://a.agents.nousresearch.com' })
    const b = entry({ id: 'b', kind: 'cloud', url: 'https://b.agents.nousresearch.com' })
    const c = entry({ id: 'c', kind: 'cloud', url: 'https://c.agents.nousresearch.com' })

    expect(cloudWebAppUrl(live({}), registry([LOCAL, a, b, c], { primary: 'c', lastUsed: 'b' }))).toBe(c.url)
    expect(cloudWebAppUrl(live({}), registry([LOCAL, a, b, c], { lastUsed: 'b' }))).toBe(b.url)
    expect(cloudWebAppUrl(live({}), registry([LOCAL, a, b, c]))).toBe(a.url)
    // SSH live, a cloud machine saved: the saved one still counts.
    expect(cloudWebAppUrl(live({ mode: 'remote', remoteKind: 'ssh' }), registry([SSH, b]))).toBe(b.url)
  })

  it('counts a remote entry cloud sync adopted, or one saved by hand at a Hermes Cloud address', () => {
    const adopted = entry({
      cloudAccountId: 'acct',
      cloudMachineId: 'machine',
      id: 'adopted',
      kind: 'remote',
      url: 'https://my-gateway.example.com/'
    })
    const byHand = entry({ id: 'hand', kind: 'remote', url: `${CLOUD}/` })
    const plainRemote = entry({ id: 'plain', kind: 'remote', url: 'https://gateway.example.com' })

    expect(cloudWebAppUrl(live({}), registry([LOCAL, adopted]))).toBe('https://my-gateway.example.com')
    expect(cloudWebAppUrl(live({}), registry([LOCAL, byHand]))).toBe(CLOUD)
    expect(cloudWebAppUrl(live({}), registry([LOCAL, plainRemote]))).toBeNull()
  })

  it('has none for local only, SSH only, or a cloud entry without an http(s) address', () => {
    expect(cloudWebAppUrl(live({}), registry([LOCAL]))).toBeNull()
    expect(
      cloudWebAppUrl(live({ baseUrl: 'http://127.0.0.1:9200', mode: 'remote', remoteKind: 'ssh' }), registry([SSH]))
    ).toBeNull()
    expect(
      cloudWebAppUrl(live({ baseUrl: 'ftp://x.agents.nousresearch.com', mode: 'remote', remoteKind: 'cloud' }), null)
    ).toBeNull()
    expect(cloudWebAppUrl(live({}), registry([entry({ id: 'x', kind: 'cloud', url: 'not a url' })]))).toBeNull()
    expect(cloudWebAppUrl(live({}), registry([entry({ id: 'x', kind: 'cloud' })]))).toBeNull()
    expect(cloudWebAppUrl(null, null)).toBeNull()
  })

  it('normalizes the address like a saved remote URL', () => {
    expect(webAppUrl(' https://atlas.agents.nousresearch.com/app//?x=1#y ')).toBe(`${CLOUD}/app`)
    expect(webAppUrl('javascript:alert(1)')).toBeNull()
  })
})

describe('the Web app nudge on the Welcome screen', () => {
  it('shows with a live cloud connection and opens that machine in the OS browser', () => {
    $connection.set(live({ baseUrl: `${CLOUD}/`, mode: 'remote', remoteKind: 'cloud' }))
    renderSplash()

    expect(nudge()).toBeTruthy()
    expect(screen.getByText(copy.webApp.body)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: copy.webApp.open }))
    expect(openExternal).toHaveBeenCalledExactlyOnceWith(CLOUD)
  })

  it('shows on a local connection when Desktop has a cloud machine connected', () => {
    $connectionsRegistry.set(registry([LOCAL, entry({ id: 'cloud', kind: 'cloud', url: CLOUD })]))
    renderSplash()

    fireEvent.click(screen.getByRole('button', { name: copy.webApp.open }))
    expect(openExternal).toHaveBeenCalledExactlyOnceWith(CLOUD)
  })

  it('shows on a local connection for an adopted or hand-saved remote cloud machine', () => {
    $connectionsRegistry.set(
      registry([LOCAL, entry({ cloudAccountId: 'a', cloudMachineId: 'm', id: 'adopted', kind: 'remote', url: CLOUD })])
    )
    const { unmount } = renderSplash()
    fireEvent.click(screen.getByRole('button', { name: copy.webApp.open }))
    expect(openExternal).toHaveBeenLastCalledWith(CLOUD)
    unmount()

    $connectionsRegistry.set(registry([LOCAL, entry({ id: 'hand', kind: 'remote', url: `${CLOUD}/` })]))
    renderSplash()
    fireEvent.click(screen.getByRole('button', { name: copy.webApp.open }))
    expect(openExternal).toHaveBeenLastCalledWith(CLOUD)
  })

  it('appears once the saved connections load after the splash mounted', () => {
    $connectionsRegistry.set(null)
    renderSplash()
    expect(nudge()).toBeNull()

    act(() => {
      $connectionsRegistry.set(registry([LOCAL, entry({ id: 'cloud', kind: 'cloud', url: CLOUD })]))
    })
    expect(nudge()).toBeTruthy()
  })

  it('stays hidden for local only and SSH only', () => {
    const { unmount } = renderSplash()
    expect(nudge()).toBeNull()
    unmount()

    $connection.set(live({ baseUrl: 'http://127.0.0.1:9200', mode: 'remote', remoteKind: 'ssh' }))
    $connectionsRegistry.set(registry([LOCAL, SSH]))
    renderSplash()
    expect(nudge()).toBeNull()
  })

  it('stays hidden inside the browser-hosted Webapp', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set(live({ baseUrl: CLOUD, mode: 'remote', remoteKind: 'cloud' }))
    renderSplash()

    expect(screen.getByRole('heading', { level: 1, name: copy.title })).toBeTruthy()
    expect(nudge()).toBeNull()
  })

  it('stays hidden for a cloud machine without an http(s) address', () => {
    $connection.set(live({ baseUrl: 'file:///tmp/x', mode: 'remote', remoteKind: 'cloud' }))
    renderSplash()

    expect(nudge()).toBeNull()
  })

  it('goes for good on this device once dismissed, across a remount and a restart', async () => {
    $connection.set(live({ baseUrl: CLOUD, mode: 'remote', remoteKind: 'cloud' }))
    const { unmount } = renderSplash()

    const dismiss = screen.getByRole('button', { name: copy.webApp.dismiss })
    dismiss.focus()
    fireEvent.click(dismiss)
    expect(nudge()).toBeNull()
    // Focus stays in the splash rather than dropping to the page body.
    expect(dismiss.ownerDocument.activeElement).toBe(screen.getByRole('region', { name: copy.title }))
    expect(window.localStorage.getItem(WEB_APP_NUDGE_DISMISSED_KEY)).toBe('true')
    expect(isSharedPreferenceKey(WEB_APP_NUDGE_DISMISSED_KEY)).toBe(false)

    unmount()
    renderSplash()
    expect(nudge()).toBeNull()

    // A restart: the store module is evaluated afresh from what this device stored.
    vi.resetModules()
    const reloaded = await import('@/store/web-app-nudge')
    expect(reloaded.$webAppNudgeDismissed.get()).toBe(true)
  })

  it('is not on the Make it yours step', () => {
    $connection.set(live({ baseUrl: CLOUD, mode: 'remote', remoteKind: 'cloud' }))
    renderSplash()
    expect(nudge()).toBeTruthy()

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: copy.style.action }))
    })
    expect(screen.getByRole('heading', { level: 1, name: copy.theme.title })).toBeTruthy()
    expect(nudge()).toBeNull()
  })
})
