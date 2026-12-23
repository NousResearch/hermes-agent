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
})
