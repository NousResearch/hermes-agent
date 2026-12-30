// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

import { PreviewReachRegistry } from '../../electron/preview-reach'

import { originalPageUrl } from './preview-origin'
import { reachablePreviewUrl } from './preview-reach'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

function installBridge(reachPreviewUrl?: unknown) {
  desktopWindow.hermesDesktop = { reachPreviewUrl } as unknown as Window['hermesDesktop']
}

afterEach(() => {
  $connection.set(null)
  delete desktopWindow.hermesDesktop
})

describe('reachablePreviewUrl', () => {
  // On a local backend the agent's localhost IS this machine's localhost —
  // rewriting would break a URL that already works.
  it('leaves a local gateway alone without touching the bridge', async () => {
    const bridge = vi.fn()

    $connection.set({ mode: 'local' } as never)
    installBridge(bridge)

    expect(await reachablePreviewUrl('http://localhost:5173/')).toBe('http://localhost:5173/')
    expect(bridge).not.toHaveBeenCalled()
  })

  it('asks main to resolve the URL on a remote gateway', async () => {
    const bridge = vi.fn(async () => 'http://127.0.0.1:45173/')

    $connection.set({ mode: 'remote' } as never)
    installBridge(bridge)

    expect(await reachablePreviewUrl('http://localhost:5173/')).toBe('http://127.0.0.1:45173/')
    expect(bridge).toHaveBeenCalledWith('http://localhost:5173/')
  })

  // The live port is temporary: kept and asked for again, it named port 39177 of the remote.
  it('forwards the remote port again when a kept page is reopened, on a live and on a renewed forward', async () => {
    const forward = vi.fn(async (_localPort: number, _remotePort: number) => {})
    const ports = [39_177, 44_681]

    const deps = {
      cancel: async () => {},
      forward,
      isCurrent: () => true,
      pickLocalPort: async () => ports.shift() ?? 0
    }

    let registry = new PreviewReachRegistry()

    $connection.set({ mode: 'remote' } as never)
    installBridge((url: string) => registry.resolve(url, deps))

    const live = await reachablePreviewUrl('http://localhost:3000/notes')
    expect(live).toBe('http://127.0.0.1:39177/notes')

    const kept = originalPageUrl('http://127.0.0.1:39177/moved?a=1#/b')
    expect(kept).toBe('http://localhost:3000/moved?a=1#/b')
    expect(await reachablePreviewUrl(kept)).toBe('http://127.0.0.1:39177/moved?a=1#/b')
    // Enter on the live address the field shows.
    expect(await reachablePreviewUrl(live)).toBe(live)

    registry = new PreviewReachRegistry()
    expect(await reachablePreviewUrl(kept)).toBe('http://127.0.0.1:44681/moved?a=1#/b')
    expect(forward.mock.calls.map(([, remote]) => remote)).toEqual([3000, 3000])
  })

  it('falls back to the original when the bridge throws', async () => {
    $connection.set({ mode: 'remote' } as never)
    installBridge(
      vi.fn(async () => {
        throw new Error('no handler')
      })
    )

    expect(await reachablePreviewUrl('http://localhost:5173/')).toBe('http://localhost:5173/')
  })

  // An older Electron main predates the handler entirely.
  it('survives a bridge with no reach method', async () => {
    $connection.set({ mode: 'remote' } as never)
    installBridge(undefined)

    expect(await reachablePreviewUrl('http://localhost:5173/')).toBe('http://localhost:5173/')
  })

  it('ignores an empty url', async () => {
    $connection.set({ mode: 'remote' } as never)
    const bridge = vi.fn()

    installBridge(bridge)

    expect(await reachablePreviewUrl('')).toBe('')
    expect(bridge).not.toHaveBeenCalled()
  })
})
