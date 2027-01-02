// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setSessionOwnerResolver } from '@/api/client'
import type { PreviewTarget } from '@/store/preview'
import { $connection, $selectedStoredSessionId } from '@/store/session'

import { PreviewReachRegistry } from '../../electron/preview-reach'

import { originalPageUrl } from './preview-origin'
import { type AddressSource, reachablePreviewUrl, startGuestAt, tabAddressSource, targetFrom } from './preview-reach'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

function installBridge(reachPreviewUrl?: unknown) {
  desktopWindow.hermesDesktop = { reachPreviewUrl } as unknown as Window['hermesDesktop']
}

afterEach(() => {
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  setApiRequestConnection(null)
  setSessionOwnerResolver(null)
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

describe('the machine of a localhost link', () => {
  const localhost: PreviewTarget = {
    kind: 'url',
    label: 'dev',
    source: 'http://localhost:5173/',
    url: 'http://localhost:5173/'
  }

  it("is the one the link was written on, not the window's or the focused chat's", async () => {
    const reached = 'http://127.0.0.1:45173/'
    const bridge = vi.fn(async () => reached)
    const guest = document.body.appendChild(document.createElement('div'))

    // A link picked at `from`, in a tab of the chat in front.
    const show = (from?: AddressSource) => {
      guest.removeAttribute('src')
      startGuestAt(
        guest,
        localhost.url,
        tabAddressSource({ connectionId: 'box-b', sessionId: 'chat-on-box-b', target: targetFrom(localhost, from) })
      )
    }

    installBridge(bridge)
    setSessionOwnerResolver(id => ({ connectionId: id === 'chat-on-box-b' ? 'box-b' : 'local', profile: 'default' }))
    $selectedStoredSessionId.set('chat-on-box-b')
    setApiRequestConnection('box-b')

    // The chat's own link, with the window on this computer.
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    show()
    await vi.waitFor(() => expect(guest.getAttribute('src')).toBe(reached))
    expect(bridge).toHaveBeenCalledExactlyOnceWith(localhost.url, { connectionId: 'box-b', profile: 'default' })

    // A pinned note of a chat on this computer, and a terminal tab of this computer, with the window on box-b.
    $connection.set({ connectionId: 'box-b', mode: 'remote' } as never)

    for (const from of ['chat-here', { connectionId: 'local' }]) {
      show(from)
      expect(guest.getAttribute('src')).toBe(localhost.url)
    }

    expect(bridge).toHaveBeenCalledOnce()
    guest.remove()
  })
})
