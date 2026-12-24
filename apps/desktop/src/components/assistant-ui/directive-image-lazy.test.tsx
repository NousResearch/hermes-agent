// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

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
  const openExternal = vi.fn().mockResolvedValue(undefined)
  desktopWindow.hermesDesktop = {
    openExternal,
    readFileDataUrl
  } as unknown as Window['hermesDesktop']

  return openExternal
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  delete desktopWindow.hermesDesktop
  $connection.set(null)
})

describe('DirectiveImage lazy loading, single-resolver routing, and reserved frame', () => {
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

  it('reads again on remount while reserving the remembered decoded frame so height does not jump', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    let payload = PNG_A
    const read = vi.fn(async () => payload)
    installBridge(read)

    const first = render(<DirectiveContent text="@image:/srv/workspaces/outputs/remount.png" />)
    const img = await waitFor(() => {
      const found = first.container.querySelector<HTMLImageElement>('img')
      expect(found?.getAttribute('src')).toBe(PNG_A)

      return found!
    })
    Object.defineProperty(img, 'naturalWidth', { value: 512 })
    Object.defineProperty(img, 'naturalHeight', { value: 288 })
    fireEvent.load(img)
    first.unmount()

    // Remount with an observer: stays deferred offscreen, reserves 341x192 (16:9) before decode,
    // reads fresh bytes once visible, and keeps the exact same 341x192 wrapper after load.
    payload = PNG_B
    installObserver()
    const second = render(
      <div data-slot="aui_thread-viewport">
        <DirectiveContent text="@image:/srv/workspaces/outputs/remount.png" />
      </div>
    )
    const placeholder = second.container.querySelector<HTMLElement>('[data-slot="aui_directive-image-placeholder"]')
    expect(placeholder).not.toBeNull()
    expect(placeholder?.style.width).toBe('341px')
    expect(placeholder?.style.maxHeight).toBe('192px')
    expect(read).toHaveBeenCalledTimes(1)

    const observer = FakeIntersectionObserver.instances.find(inst => inst.observed.has(placeholder!))
    act(() => observer!.trigger(placeholder!, true))
    await waitFor(() => expect(second.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(read).toHaveBeenCalledTimes(2)
    const wrapper = second.container.querySelector<HTMLElement>('[data-slot="aui_directive-image"]')?.parentElement
    expect(wrapper?.style.width).toBe('341px')
    expect(wrapper?.style.maxHeight).toBe('192px')
  })

  it('reads again on profile switch without reusing another profile image', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    let payload = PNG_A
    const read = vi.fn(async () => payload)
    installBridge(read)

    $connection.set({ connectionId: 'local', mode: 'local', profile: 'alpha' } as never)
    const alpha = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    await waitFor(() => expect(alpha.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    expect(read).toHaveBeenCalledTimes(1)
    alpha.unmount()

    payload = PNG_B
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'beta' } as never)
    const beta = render(<DirectiveContent text="@image:/tmp/shared-name.png" />)
    await waitFor(() => expect(beta.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(read).toHaveBeenCalledTimes(2)
    beta.unmount()
  })

  it('keeps a mounted scoped tile pinned to its ComposerScope owner, routes profileOnly through resolveMediaDisplaySrc even on a local foreground, and keeps explicit local native', async () => {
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

    // profileOnly omits connectionId so the profile's own route applies — even on a local foreground.
    api.mockClear()
    readFileDataUrl.mockClear()
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
    const profileOnlyLocal = render(
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'alpha', profileOnly: true, target: 'tile:2' }}
      >
        <DirectiveContent text="@image:/srv/profile-only.png" />
      </ComposerScopeProvider>
    )
    await waitFor(() => expect(profileOnlyLocal.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0]?.[0]?.connectionId).toBeUndefined()
    expect(api.mock.calls[0]?.[0]?.profile).toBe('alpha')
    expect(readFileDataUrl).not.toHaveBeenCalled()

    // Explicit local connectionId uses the native reader (and defers network files) even while foreground is remote.
    $connection.set({
      baseUrl: 'https://gw.example',
      connectionId: 'gw-1',
      mode: 'remote',
      profile: 'beta',
      remoteKind: 'url'
    } as never)
    const localView = render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'alpha', target: 'tile:3' }}>
        <DirectiveContent text="@image:/local/only.png" />
      </ComposerScopeProvider>
    )
    await waitFor(() => expect(localView.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(readFileDataUrl).toHaveBeenCalledWith('/local/only.png', 'automatic')

    readFileDataUrl.mockClear()
    const networkLocalView = render(
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'alpha', target: 'tile:4' }}>
        <DirectiveContent text="@image:file://nas/share/secret.png" />
      </ComposerScopeProvider>
    )
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(networkLocalView.container.querySelector('[data-slot="aui_directive-chip"]')).not.toBeNull()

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

  it('reads a profile-only preview again after switching primary gateways with the same path', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    const { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } = await import('@/app/chat/composer/scope')
    const api = vi.fn().mockResolvedValueOnce({ dataUrl: PNG_A }).mockResolvedValueOnce({ dataUrl: PNG_B })
    desktopWindow.hermesDesktop = {
      api,
      openExternal: vi.fn().mockResolvedValue(undefined),
      readFileDataUrl: vi.fn()
    } as unknown as Window['hermesDesktop']

    function open(connectionId: string) {
      $connection.set({ connectionId, mode: 'remote', profile: 'default' } as never)
      const scope = { ...MAIN_COMPOSER_SCOPE, connectionId, profile: 'default', profileOnly: true }

      return render(
        <ComposerScopeProvider value={scope}>
          <DirectiveContent text="@image:/srv/result.png" />
        </ComposerScopeProvider>
      )
    }

    const first = open('primary-a')
    await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    first.unmount()

    const second = open('primary-b')
    await waitFor(() => expect(second.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(api).toHaveBeenCalledTimes(2)
    expect(api.mock.calls[1]?.[0].connectionId).toBeUndefined()
  })

  it('reads fresh bytes on mount after a saved connection URL or SSH host is edited with the same connectionId', async () => {
    vi.stubGlobal('IntersectionObserver', undefined)
    let payload = PNG_A
    const api = vi.fn(async () => ({ dataUrl: payload }))
    desktopWindow.hermesDesktop = {
      api,
      openExternal: vi.fn().mockResolvedValue(undefined),
      readFileDataUrl: vi.fn()
    } as unknown as Window['hermesDesktop']

    $connection.set({
      baseUrl: 'https://host-a.example',
      connectionId: 'gw-edit',
      mode: 'remote',
      profile: 'default',
      remoteKind: 'url'
    } as never)

    const first = render(<DirectiveContent text="@image:/srv/repoint.png" />)
    await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
    first.unmount()

    payload = PNG_B
    $connection.set({
      baseUrl: 'https://host-b.example',
      connectionId: 'gw-edit',
      mode: 'remote',
      profile: 'default',
      remoteKind: 'url'
    } as never)
    const second = render(<DirectiveContent text="@image:/srv/repoint.png" />)
    await waitFor(() => expect(second.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
    expect(api).toHaveBeenCalledTimes(2)
    second.unmount()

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
  })

  it.each(['image_generate', 'computer_use', 'mcp_playwright_take_screenshot'])(
    'reads fresh bytes on mount when a file is overwritten after %s',
    async toolName => {
      vi.stubGlobal('IntersectionObserver', undefined)
      let payload = PNG_A
      const read = vi.fn(async () => payload)
      installBridge(read)

      const first = render(<DirectiveContent text={`@image:/tmp/${toolName}.png`} />)
      await waitFor(() => expect(first.container.querySelector('img')?.getAttribute('src')).toBe(PNG_A))
      expect(read).toHaveBeenCalledTimes(1)
      first.unmount()

      payload = PNG_B
      const second = render(<DirectiveContent text={`@image:/tmp/${toolName}.png`} />)
      await waitFor(() => expect(second.container.querySelector('img')?.getAttribute('src')).toBe(PNG_B))
      expect(read).toHaveBeenCalledTimes(2)
    }
  )
})
