// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import { $workspaceChangeTick } from '@/store/workspace-events'

import { DirectiveContent } from './directive-content'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const PNG_A = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB='
const PNG_B = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAAC='

class FakeIntersectionObserver {
  static instances: FakeIntersectionObserver[] = []
  readonly callback: IntersectionObserverCallback
  readonly options: IntersectionObserverInit | undefined
  readonly observed = new Set<Element>()

  constructor(callback: IntersectionObserverCallback, options?: IntersectionObserverInit) {
    this.callback = callback
    this.options = options
    FakeIntersectionObserver.instances.push(this)
  }

  observe(target: Element) {
    this.observed.add(target)
  }

  unobserve(target: Element) {
    this.observed.delete(target)
  }

  disconnect() {
    this.observed.clear()
  }

  takeRecords(): IntersectionObserverEntry[] {
    return []
  }

  trigger(target: Element, isIntersecting = true) {
    this.callback([{ isIntersecting, target } as IntersectionObserverEntry], this as unknown as IntersectionObserver)
  }
}

function installObserver() {
  FakeIntersectionObserver.instances = []
  vi.stubGlobal('IntersectionObserver', FakeIntersectionObserver)
}

function installBridge(readFileDataUrl: (path: string) => Promise<unknown>) {
  desktopWindow.hermesDesktop = {
    openExternal: vi.fn().mockResolvedValue(undefined),
    readFileDataUrl
  } as unknown as Window['hermesDesktop']
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  delete desktopWindow.hermesDesktop
  $connection.set(null)
})

describe('DirectiveImage lazy loading, caching, and reserved frame', () => {
  it('waits until the placeholder approaches the thread viewport before reading, without pulsing offscreen', async () => {
    installObserver()
    const read = vi.fn(async () => PNG_A)
    installBridge(read)

    const { container } = render(
      <div data-slot="aui_thread-viewport">
        <DirectiveContent text="@image:/srv/workspaces/outputs/bench-3.png" />
      </div>
    )

    const placeholder = container.querySelector<HTMLElement>('[data-slot="aui_directive-image-placeholder"]')
    expect(placeholder).not.toBeNull()
    expect(placeholder?.className).not.toContain('animate-pulse')
    // Cold frame reserves full 192px preview height (4:3) so loading causes no vertical jump.
    expect(placeholder?.style.maxHeight).toBe('192px')
    expect(placeholder?.style.width).toBe('256px')
    expect(placeholder?.style.maxWidth).toBe('100%')
    expect(read).not.toHaveBeenCalled()

    const observer = FakeIntersectionObserver.instances.find(inst => inst.observed.has(placeholder!))
    expect(observer).toBeDefined()
    expect(observer?.options?.root).toBe(container.querySelector('[data-slot="aui_thread-viewport"]'))
    expect(observer?.options?.rootMargin).toBe('600px 0px')

    act(() => observer!.trigger(placeholder!, true))
    expect(read).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))

    // Loaded wrapper preserves the exact same frame height and width on this mount.
    const wrapper = container.querySelector<HTMLElement>('[data-slot="aui_directive-image"]')?.parentElement
    expect(wrapper?.style.maxHeight).toBe('192px')
    expect(wrapper?.style.width).toBe('256px')
  })

  it('loads an image once across remounts and coalesces concurrent mounts, while remembering dimensions', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    const read = vi.fn(async () => PNG_A)
    installBridge(read)

    const first = render(
      <>
        <DirectiveContent text="@image:/srv/workspaces/outputs/once.png" />
        <DirectiveContent text="@image:/srv/workspaces/outputs/once.png" />
      </>
    )

    expect(read).toHaveBeenCalledTimes(1)
    const imgs = await waitFor(() => {
      const found = first.container.querySelectorAll<HTMLImageElement>('img')
      expect(found).toHaveLength(2)

      return found
    })
    Object.defineProperty(imgs[0], 'naturalWidth', { value: 512 })
    Object.defineProperty(imgs[0], 'naturalHeight', { value: 288 })
    fireEvent.load(imgs[0])
    first.unmount()

    // Even with an IntersectionObserver installed, a cached image paints synchronously without re-reading.
    installObserver()
    const second = render(<DirectiveContent text="@image:/srv/workspaces/outputs/once.png" />)
    expect(read).toHaveBeenCalledTimes(1)
    const remountedImg = second.container.querySelector<HTMLImageElement>('img')
    expect(remountedImg?.getAttribute('src')).toBe(PNG_A)
    const wrapper = second.container.querySelector<HTMLElement>('[data-slot="aui_directive-image"]')?.parentElement
    // Measured 512x288 (16:9) scales to 341x192 on the next mount.
    expect(wrapper?.style.width).toBe('341px')
    expect(wrapper?.style.maxHeight).toBe('192px')
  })

  it('isolates cache entries by profile and invalidates on workspace change', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    let payload = PNG_A
    const read = vi.fn(async () => payload)
    installBridge(read)

    $connection.set({ connectionId: 'local', mode: 'local', profile: 'alpha' } as never)
    const alpha = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    await waitFor(() => expect(alpha.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    expect(read).toHaveBeenCalledTimes(1)
    alpha.unmount()

    // Different profile must not reuse alpha's cached bytes.
    payload = PNG_B
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'beta' } as never)
    const beta = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    await waitFor(() => expect(beta.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(read).toHaveBeenCalledTimes(2)
    beta.unmount()

    // Returning to alpha before a workspace change still hits alpha's cache.
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'alpha' } as never)
    const alphaWarm = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    expect(alphaWarm.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A)
    expect(read).toHaveBeenCalledTimes(2)
    alphaWarm.unmount()

    // A workspace mutation invalidates cached bytes so the updated image is fetched.
    $workspaceChangeTick.set($workspaceChangeTick.get() + 1)
    const alphaFresh = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    await waitFor(() => expect(alphaFresh.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(read).toHaveBeenCalledTimes(3)
  })

  it('keeps a mounted scoped tile pinned to its ComposerScope owner when foreground profile changes, and honors profileOnly and native local routes', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    const { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } = await import('@/app/chat/composer/scope')
    const api = vi.fn(async (req: { connectionId?: string; profile?: string }) =>
      req.profile === 'alpha' ? { dataUrl: PNG_A } : { dataUrl: '' }
    )
    const readFileDataUrl = vi.fn(async () => PNG_B)
    desktopWindow.hermesDesktop = {
      api,
      openExternal: vi.fn().mockResolvedValue(undefined),
      readFileDataUrl
    } as unknown as Window['hermesDesktop']

    $connection.set({
      baseUrl: 'https://gw.example',
      connectionId: 'gw-1',
      mode: 'remote',
      profile: 'alpha',
      remoteKind: 'url'
    } as never)

    const view = render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'gw-1', profile: 'alpha', target: 'tile:1' }}>
        <DirectiveContent text="@image:/srv/only-alpha.png" />
      </ComposerScopeProvider>
    )

    await waitFor(() => expect(view.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0]?.[0]).toMatchObject({ connectionId: 'gw-1', profile: 'alpha' })

    // Switching the foreground profile to beta must leave the alpha tile's image intact with no beta read.
    act(() => {
      $connection.set({
        baseUrl: 'https://gw.example',
        connectionId: 'gw-1',
        mode: 'remote',
        profile: 'beta',
        remoteKind: 'url'
      } as never)
    })

    expect(view.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A)
    expect(view.container.querySelector('[data-slot="aui_directive-chip"]')).toBeNull()
    expect(api).toHaveBeenCalledTimes(1)

    // profileOnly omits connectionId so the profile's own route applies.
    api.mockClear()
    const profileOnlyView = render(
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'primary-1', profile: 'alpha', profileOnly: true, target: 'tile:2' }}
      >
        <DirectiveContent text="@image:/srv/profile-only.png" />
      </ComposerScopeProvider>
    )
    await waitFor(() => expect(profileOnlyView.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(api.mock.calls[0]?.[0]?.profile).toBe('alpha')

    // Explicit local connectionId uses the native reader even while the foreground is remote.
    const localView = render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'alpha', target: 'tile:3' }}>
        <DirectiveContent text="@image:/local/only.png" />
      </ComposerScopeProvider>
    )
    await waitFor(() => expect(localView.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(readFileDataUrl).toHaveBeenCalledWith('/local/only.png', 'automatic')

    // A real owner change on the tile reloads from the new owner.
    api.mockClear()
    view.rerender(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'gw-1', profile: 'beta', target: 'tile:1' }}>
        <DirectiveContent text="@image:/srv/only-alpha.png" />
      </ComposerScopeProvider>
    )
    await waitFor(() => expect(api).toHaveBeenCalledTimes(1))
    expect(api.mock.calls[0]?.[0]).toMatchObject({ connectionId: 'gw-1', profile: 'beta' })
    await waitFor(() => expect(view.container.querySelector('[data-slot="aui_directive-chip"]')).not.toBeNull())
  })

  it('invalidates cached previews when a saved connection URL or SSH host is edited with the same connectionId', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    const { $connectionsRegistry } = await import('@/store/connection-registry-state')
    let payload = PNG_A
    const api = vi.fn(async () => ({ dataUrl: payload }))
    desktopWindow.hermesDesktop = {
      api,
      openExternal: vi.fn().mockResolvedValue(undefined),
      readFileDataUrl: vi.fn()
    } as unknown as Window['hermesDesktop']

    try {
      $connectionsRegistry.set({
        connections: [
          { id: 'gw-edit', kind: 'remote', label: 'Box', tokenPreview: null, tokenSet: false, url: 'https://host-a.example' }
        ],
        primary: 'gw-edit',
        secureTokenStorage: true,
        version: 2
      } as never)
      $connection.set({
        baseUrl: 'https://host-a.example',
        connectionId: 'gw-edit',
        mode: 'remote',
        profile: 'default',
        remoteKind: 'url'
      } as never)

      const first = render(<DirectiveContent text="@image:/srv/repoint.png" />)
      await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
      expect(api).toHaveBeenCalledTimes(1)

      // Repoint the same connectionId to host-b (URL edit): mounted and remounted images must re-fetch.
      payload = PNG_B
      act(() => {
        $connectionsRegistry.set({
          connections: [
            { id: 'gw-edit', kind: 'remote', label: 'Box', tokenPreview: null, tokenSet: false, url: 'https://host-b.example' }
          ],
          primary: 'gw-edit',
          secureTokenStorage: true,
          version: 2
        } as never)
        $connection.set({
          baseUrl: 'https://host-b.example',
          connectionId: 'gw-edit',
          mode: 'remote',
          profile: 'default',
          remoteKind: 'url'
        } as never)
      })
      await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
      expect(api).toHaveBeenCalledTimes(2)
      first.unmount()

      // SSH host edit keeping the same connectionId also invalidates.
      payload = PNG_A
      $connection.set({
        baseUrl: 'http://127.0.0.1:4100',
        connectionId: 'ssh-edit',
        mode: 'remote',
        profile: 'default',
        remoteHost: 'ssh-a.example',
        remoteIdentity: 'ssh-a.example',
        remoteKind: 'ssh'
      } as never)
      const sshFirst = render(<DirectiveContent text="@image:/srv/ssh.png" />)
      await waitFor(() => expect(sshFirst.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
      sshFirst.unmount()

      payload = PNG_B
      $connection.set({
        baseUrl: 'http://127.0.0.1:4100',
        connectionId: 'ssh-edit',
        mode: 'remote',
        profile: 'default',
        remoteHost: 'ssh-b.example',
        remoteIdentity: 'ssh-b.example',
        remoteKind: 'ssh'
      } as never)
      const sshSecond = render(<DirectiveContent text="@image:/srv/ssh.png" />)
      await waitFor(() => expect(sshSecond.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
      expect(api).toHaveBeenCalledTimes(4)
    } finally {
      $connectionsRegistry.set(null)
    }
  })

  it.each(['image_generate', 'computer_use', 'mcp_playwright_take_screenshot'])(
    'invalidates cached previews immediately when %s finishes without matching MUTATING_TOOL_RE',
    async toolName => {
      vi.stubGlobal('IntersectionObserver', undefined)
      const { handleToolEvent } = await import('@/app/session/hooks/use-message-stream/gateway-event/tools')
      let payload = PNG_A
      const read = vi.fn(async () => payload)
      installBridge(read)

      const first = render(<DirectiveContent text={`@image:/tmp/${toolName}.png`} />)
      await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
      expect(read).toHaveBeenCalledTimes(1)
      first.unmount()

      payload = PNG_B
      const eventPayload = { args: { path: `/tmp/${toolName}.png` }, name: toolName, result: { ok: true } }
      handleToolEvent({
        deps: {},
        event: { payload: eventPayload, session_id: '', type: 'tool.complete' },
        explicitSid: '',
        fromActiveSource: () => true,
        isActiveEvent: true,
        occurredAt: 0,
        payload: eventPayload,
        scheduleConfigRefresh: vi.fn(),
        sessionId: null
      } as never)

      const second = render(<DirectiveContent text={`@image:/tmp/${toolName}.png`} />)
      await waitFor(() => expect(second.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
      expect(read).toHaveBeenCalledTimes(2)
    }
  )
})
