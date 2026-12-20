// @vitest-environment jsdom
import { act, type ReactNode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { EVENTS_CONNECT_TIMEOUT_MS, EVENTS_MAX_RECONNECT_ATTEMPTS } from '@/lib/events-reconnect'

// Static on purpose: a dynamic import inside a test charges ChatSidebar's cold
// module transform to that test's timeout, and a test that times out mid-import
// resumes later and opens a socket inside the next test.
import { ChatSidebar } from './ChatSidebar'

const apiMocks = vi.hoisted(() => ({
  buildWsUrl: vi.fn(async () => 'ws://localhost/api/events?channel=chat-1'),
  getModelInfo: vi.fn(async () => ({
    capabilities: { supports_reasoning: false },
    model: 'test/model'
  }))
}))

const gatewayMocks = vi.hoisted(() => {
  const handlers = new Map<string, (event: unknown) => void>()
  return {
    constructed: 0,
    close: vi.fn(),
    connect: vi.fn(async () => undefined),
    handlers,
    lastSocketClose: null as { code: number; reason: string } | null,
    on: vi.fn((event: string, handler: (event: unknown) => void) => {
      handlers.set(event, handler)
      return () => handlers.delete(event)
    }),
    onState: vi.fn((handler: (state: string) => void): (() => void) => {
      handler('open')
      return () => undefined
    }),
    request: vi.fn(async () => ({ session_id: 'sidecar-1' }))
  }
})

const reloadMocks = vi.hoisted(() => ({
  maybeReloadForLoopbackWsAuthFailure: vi.fn(() => true)
}))

const reasoningPickerMocks = vi.hoisted(() => ({
  props: null as { onChanged?: (effort: string) => void } | null
}))

const routerMocks = vi.hoisted(() => ({ navigate: vi.fn() }))

vi.mock('react-router', () => ({
  useNavigate: () => routerMocks.navigate
}))

vi.mock('@/lib/api', () => ({
  HERMES_BASE_PATH: '',
  api: { getModelInfo: apiMocks.getModelInfo },
  buildWsUrl: apiMocks.buildWsUrl
}))
vi.mock('@/lib/dashboard-auth-reload', () => ({
  maybeReloadForLoopbackWsAuthFailure: reloadMocks.maybeReloadForLoopbackWsAuthFailure
}))
vi.mock('@/lib/gatewayClient', () => ({
  GatewayClient: class {
    constructor() {
      gatewayMocks.constructed += 1
    }
    close = gatewayMocks.close
    connect = gatewayMocks.connect
    get lastSocketClose() {
      return gatewayMocks.lastSocketClose
    }
    on = gatewayMocks.on
    onState = gatewayMocks.onState
    request = gatewayMocks.request
  }
}))
vi.mock('@/components/ModelPickerDialog', () => ({
  ModelPickerDialog: () => null
}))
vi.mock('@/components/ModelReloadConfirm', () => ({
  ModelReloadConfirm: () => null
}))
vi.mock('@/components/ReasoningPicker', () => ({
  ReasoningPicker: (props: { onChanged?: (effort: string) => void }) => {
    reasoningPickerMocks.props = props
    return null
  }
}))
vi.mock('@nous-research/ui/ui/components/button', () => ({
  Button: ({ children, onClick }: { children?: ReactNode; onClick?: () => void }) => (
    <button onClick={onClick}>{children}</button>
  )
}))
vi.mock('@nous-research/ui/ui/components/badge', () => ({
  Badge: ({ children }: { children?: ReactNode }) => <span>{children}</span>
}))
vi.mock('@nous-research/ui/ui/components/card', () => ({
  Card: ({ children }: { children?: ReactNode }) => <div>{children}</div>
}))

type EventLike = { code?: number; data?: string }

class FakeWebSocket {
  static CONNECTING = 0
  static OPEN = 1
  static CLOSING = 2
  static CLOSED = 3
  static instances: FakeWebSocket[] = []

  private listeners = new Map<string, Array<(event: EventLike) => void>>()
  readonly url: string
  readyState = FakeWebSocket.CONNECTING
  closed = false
  sent: string[] = []

  constructor(url: string) {
    this.url = url
    FakeWebSocket.instances.push(this)
  }

  addEventListener(type: string, listener: (event: EventLike) => void) {
    const listeners = this.listeners.get(type) ?? []
    listeners.push(listener)
    this.listeners.set(type, listeners)
  }

  removeEventListener(type: string, listener: (event: EventLike) => void) {
    this.listeners.set(
      type,
      (this.listeners.get(type) ?? []).filter(l => l !== listener)
    )
  }

  send(data: string) {
    this.sent.push(data)
  }

  close() {
    if (this.closed) {
      return
    }
    this.closed = true
    // Real sockets deliver a close event for a client-initiated close too;
    // the shared client relies on it to settle a pending handshake.
    this.emit('close', { code: 1005 })
  }

  emit(type: string, event: EventLike) {
    if (type === 'open') {
      this.readyState = FakeWebSocket.OPEN
    } else if (type === 'close') {
      this.readyState = FakeWebSocket.CLOSED
    }
    // Snapshot: `once` listeners remove themselves while we iterate.
    for (const listener of [...(this.listeners.get(type) ?? [])]) {
      listener(event)
    }
  }
}

let container: HTMLDivElement
let root: Root

async function render(ui: ReactNode) {
  container = document.createElement('div')
  document.body.append(container)
  root = createRoot(container)
  await act(async () => root.render(ui))
}

beforeEach(() => {
  FakeWebSocket.instances = []
  gatewayMocks.lastSocketClose = null
  reasoningPickerMocks.props = null
  vi.clearAllMocks()
  apiMocks.buildWsUrl.mockReset()
  apiMocks.buildWsUrl.mockResolvedValue('ws://localhost/api/events?channel=chat-1')
  reloadMocks.maybeReloadForLoopbackWsAuthFailure.mockReturnValue(true)
  vi.stubGlobal('WebSocket', FakeWebSocket)
})

afterEach(async () => {
  await act(async () => root?.unmount())
  container?.remove()
  vi.unstubAllGlobals()
})

describe('ChatSidebar event socket', () => {
  it('routes loopback 4401 closes through stale-token recovery', async () => {
    await render(<ChatSidebar channel="chat-1" />)

    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
    expect(apiMocks.buildWsUrl).toHaveBeenCalledWith('/api/events', {
      channel: 'chat-1'
    })

    FakeWebSocket.instances[0].emit('close', { code: 4401 })

    expect(reloadMocks.maybeReloadForLoopbackWsAuthFailure).toHaveBeenCalledWith(4401)
  })

  /** The PTY-side events socket of the chat tab, opened and ready. */
  async function openedFeedSocket() {
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
    const socket = FakeWebSocket.instances[FakeWebSocket.instances.length - 1]
    await act(async () => {
      socket.emit('open', {})
    })
    return socket
  }

  function feedEvent(payload: Record<string, unknown>) {
    return {
      data: JSON.stringify({
        jsonrpc: '2.0',
        method: 'event',
        params: { type: 'session.info', payload }
      })
    }
  }

  it('shows the PTY runtime model after a fallback swap (#54509)', async () => {
    apiMocks.getModelInfo.mockResolvedValue({
      capabilities: { supports_reasoning: false },
      model: 'configured-primary'
    })

    await render(<ChatSidebar channel="chat-1" />)

    // The badge seeds from config (/api/model/info): the configured primary.
    await vi.waitFor(() =>
      expect(container.textContent).toContain('configured-primary')
    )

    // End-of-turn `session.info` from the PTY chat session: a provider
    // fallback replaced the configured primary mid-turn, so the agent's
    // runtime model is the one that actually answered. The badge must
    // follow the runtime identity over config.yaml.
    const socket = await openedFeedSocket()
    await act(async () => {
      socket.emit(
        'message',
        feedEvent({ model: 'runtime-fallback', provider: 'fallback-provider' })
      )
    })

    expect(container.textContent).toContain('runtime-fallback')
    expect(container.textContent).not.toContain('configured-primary')
  })

  it('keeps showing the configured model until the PTY reports a runtime one', async () => {
    apiMocks.getModelInfo.mockResolvedValue({
      capabilities: { supports_reasoning: false },
      model: 'configured-primary'
    })

    await render(<ChatSidebar channel="chat-1" />)
    await openedFeedSocket()

    // A session.info without a usable model (e.g. a title-only update)
    // must not blank the badge: config stays the source until the PTY
    // chat session reports its runtime identity.
    const socket = FakeWebSocket.instances[FakeWebSocket.instances.length - 1]
    await act(async () => {
      socket.emit('message', feedEvent({ title: 'Some session title' }))
    })

    expect(container.textContent).toContain('configured-primary')
  })

  it("ignores the synchronous sidecar state replay", async () => {
    await render(<ChatSidebar channel="chat-1" />);
    await vi.waitFor(() => expect(gatewayMocks.onState).toHaveBeenCalled());

    const redialHandler = gatewayMocks.onState.mock.calls[1][0] as (s: string) => void;
    // The mock invokes the initial replay synchronously during subscription.
    // A later closed transition must still schedule a retry.
    redialHandler("closed");
    await vi.waitFor(
      () => expect(gatewayMocks.connect).toHaveBeenCalledTimes(2),
      { timeout: 3000 },
    );
  });

  it("auto-redials the JSON-RPC sidecar after a transient close (#95951)", async () => {
    await render(<ChatSidebar channel="chat-1" />);

    // The sidecar subscribes state handlers via onState; the first
    // subscription's mock call receives the handler we can drive.
    await vi.waitFor(() => expect(gatewayMocks.onState).toHaveBeenCalled());
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1);

    // A service-restart close reports 'closed'. The connection owner
    // schedules a version bump after the 250ms first-attempt backoff,
    // which rebuilds the client and dials again. (onState call [0] is the
    // state badge subscription; the redial owner is call [1].)
    const stateHandler = gatewayMocks.onState.mock
      .calls[1][0] as (s: string) => void;
    act(() => stateHandler("closed"));

    await vi.waitFor(
      () => expect(gatewayMocks.connect).toHaveBeenCalledTimes(2),
      { timeout: 3000 },
    );
  });
})

describe('ChatSidebar event socket reconnect', () => {
  beforeEach(() => {
    // Not loopback: exercise the gated-mode path so closes fall through to
    // the reconnect logic instead of triggering a page reload.
    reloadMocks.maybeReloadForLoopbackWsAuthFailure.mockReturnValue(false)
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  async function renderSidebar() {
    await render(<ChatSidebar channel="chat-1" />)
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1))
  }

  /** Advance timers and flush the async `connect()` that fires on the tick. */
  async function advance(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  }

  it('reconnects after a transient close', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    expect(FakeWebSocket.instances).toHaveLength(1)

    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(apiMocks.buildWsUrl).toHaveBeenCalledTimes(2)
  })

  it('keeps retrying when reconnect URL construction fails', async () => {
    await renderSidebar()
    apiMocks.buildWsUrl
      .mockRejectedValueOnce(new Error('ticket endpoint unavailable'))
      .mockResolvedValue('ws://localhost/api/events?channel=chat-1')

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })

    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(1)

    await advance(2_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(apiMocks.buildWsUrl).toHaveBeenCalledTimes(3)
  })

  it("surfaces a gave-up banner when the sidecar redial budget is exhausted (#95951)", async () => {
    // The file-wide onState mock immediately reports "open" to every new
    // subscription — that would reset the sidecar's redial counter after
    // every rebuild and the budget would never exhaust. Collect the
    // handlers and drive the state sequence ourselves.
    const originalImpl = gatewayMocks.onState.getMockImplementation();
    const stateHandlers: Array<(s: string) => void> = [];
    gatewayMocks.onState.mockImplementation((handler: (s: string) => void) => {
      stateHandlers.push(handler);
      return () => undefined;
    });

    try {
      await render(<ChatSidebar channel="chat-1" />);
      expect(stateHandlers.length).toBeGreaterThanOrEqual(2);

      // Exhaust the budget: each failed attempt re-runs the socket effect
      // (new handler subscribed), so drive the LATEST subscription each
      // round and advance past that round's backoff (250 * 2^n, capped 3s).
      for (let round = 0; round < 5; round += 1) {
        const handler = stateHandlers[stateHandlers.length - 1];
        await act(async () => {
          handler("error");
        });
        await advance(4_000);
        expect(gatewayMocks.connect).toHaveBeenCalledTimes(2 + round);
      }

      // One more drop with the budget spent: no further connect is
      // scheduled, and the banner reports give-up.
      const finalHandler = stateHandlers[stateHandlers.length - 1];
      await act(async () => {
        finalHandler("closed");
      });
      await advance(4_000);
      expect(gatewayMocks.connect).toHaveBeenCalledTimes(6);
      expect(container?.textContent ?? "").toContain("gave up after 5 attempts");
    } finally {
      gatewayMocks.onState.mockImplementation(originalImpl!);
    }
  });

  it('times out a stalled URL request and retries', async () => {
    let resolveStalledRequest!: (url: string) => void
    await renderSidebar()

    apiMocks.buildWsUrl
      .mockImplementationOnce(
        () =>
          new Promise<string>(resolve => {
            resolveStalledRequest = resolve
          })
      )
      .mockResolvedValue('ws://localhost/api/events?channel=chat-1')

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })

    await advance(1_000 + EVENTS_CONNECT_TIMEOUT_MS)
    expect(FakeWebSocket.instances).toHaveLength(1)

    // A late ticket response from the timed-out attempt must not create a
    // superseded socket alongside the scheduled replacement.
    await act(async () => {
      resolveStalledRequest('ws://localhost/api/events?channel=stale')
      await Promise.resolve()
    })
    expect(FakeWebSocket.instances).toHaveLength(1)

    await advance(2_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(apiMocks.buildWsUrl).toHaveBeenCalledTimes(3)
  })

  it('times out a stalled WebSocket handshake and retries', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)

    await advance(EVENTS_CONNECT_TIMEOUT_MS)
    expect(FakeWebSocket.instances[1].closed).toBe(true)

    await advance(2_000)
    expect(FakeWebSocket.instances).toHaveLength(3)
  })

  it('backs off exponentially across repeated failures', async () => {
    await renderSidebar()

    // 1s, then 2s, then 4s — a socket that never opens keeps backing off.
    for (const [index, delay] of [1_000, 2_000, 4_000].entries()) {
      await act(async () => {
        FakeWebSocket.instances[index].emit('close', { code: 1006 })
      })

      // The previous (shorter) delay must not be enough to fire this one.
      if (index > 0) {
        await advance(delay - 1)
        expect(FakeWebSocket.instances).toHaveLength(index + 1)
      }

      await advance(delay)
      expect(FakeWebSocket.instances).toHaveLength(index + 2)
    }
  })

  it('schedules only one retry when error and close both fire', async () => {
    await renderSidebar()

    // A failed socket emits `error` then `close`. Scheduling from both
    // paths would queue two timers and leak the untracked one.
    await act(async () => {
      FakeWebSocket.instances[0].emit('error', {})
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })

    await advance(1_000)
    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
    })
    await advance(29_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
  })

  it('resets the backoff after a connection stays open past the grace window', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)

    // Reconnected and stable — the next drop should start from 1s again, not 2s.
    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
    })
    await advance(10_000)
    await act(async () => {
      FakeWebSocket.instances[1].emit('close', { code: 1006 })
    })
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(3)
  })

  it('does not reset the backoff when a connection opens only briefly', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)

    // Open → immediate close is a flap: the ladder continues at 2s, not 1s.
    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
      FakeWebSocket.instances[1].emit('close', { code: 1006 })
    })
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(3)
  })

  it('gives up after the attempt cap even when every socket opens briefly first', async () => {
    await renderSidebar()

    for (let i = 0; i < 40; i++) {
      const socket = FakeWebSocket.instances[FakeWebSocket.instances.length - 1]
      await act(async () => {
        socket.emit('open', {})
        socket.emit('close', { code: 1006 })
      })
      await advance(30_000)
    }

    // A flapping socket must not refill the ladder: 15 retries + the initial connection.
    expect(FakeWebSocket.instances.length).toBeLessThanOrEqual(EVENTS_MAX_RECONNECT_ATTEMPTS + 1)
    expect(container.textContent).toContain('stopped after')
  })

  it('does not retry auth rejections', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 4403 })
    })

    await advance(60_000)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })

  it('does not retry a normal closure', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1000 })
    })

    await advance(60_000)
    expect(FakeWebSocket.instances).toHaveLength(1)
  })

  it('gives up after the attempt cap instead of retrying forever', async () => {
    await renderSidebar()

    for (let i = 0; i < 40; i++) {
      const socket = FakeWebSocket.instances[FakeWebSocket.instances.length - 1]
      await act(async () => {
        socket.emit('close', { code: 1006 })
      })
      await advance(30_000)
    }

    // 15 retries + the initial connection.
    expect(FakeWebSocket.instances.length).toBeLessThanOrEqual(16)
  })

  it('clears its own banner on a successful reconnect', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    expect(container.textContent).toContain('Live tool activity paused')

    await advance(1_000)
    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
    })

    // Banner gone entirely — including the "Reconnect side panel" button,
    // which only renders while `error` is set.
    expect(container.textContent).not.toContain('Live tool activity')
  })

  it('does not clear a credential warning when the feed recovers', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    await advance(1_000)

    // A sidecar error lands while the events socket is still reconnecting.
    // The banner is shared, so a blind `setError(null)` on reconnect would
    // hide a real problem the user needs to see.
    await act(async () => {
      gatewayMocks.handlers.get('error')?.({
        payload: { message: 'ANTHROPIC_API_KEY is not set' }
      })
    })

    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
    })

    expect(container.textContent).toContain('ANTHROPIC_API_KEY is not set')
  })

  it('does not overwrite a sidecar error when the feed drops', async () => {
    await renderSidebar()

    // A sidecar error is already on the banner...
    await act(async () => {
      gatewayMocks.handlers.get('error')?.({
        payload: { message: 'ANTHROPIC_API_KEY is not set' }
      })
    })

    // ...when the events feed drops. `error` is that message's only home,
    // so overwriting it loses the warning permanently — the feed's own
    // banner would later clear itself to null and the sidecar never
    // re-emits.
    await act(async () => {
      FakeWebSocket.instances[0].emit('error', {})
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })

    expect(container.textContent).toContain('ANTHROPIC_API_KEY is not set')
    // The disconnect message must not have replaced it. (Matching the
    // banner text specifically — the reconnect button label is expected to
    // be present whenever a banner shows.)
    expect(container.textContent).not.toContain('Live tool activity paused')
  })

  it('offers Add key and Switch model when the gateway reports a missing key', async () => {
    await renderSidebar()

    await act(async () => {
      gatewayMocks.handlers.get('session.info')?.({
        payload: {
          credential_warning: "No API key configured for provider 'openrouter'. First message will fail."
        }
      })
    })

    const buttons = Array.from(container.querySelectorAll('button'))
    const labels = buttons.map(b => b.textContent?.trim())
    expect(labels).toContain('Add key')
    expect(labels).toContain('Switch model')

    // Add key must be an in-app route change: a full page load would tear down
    // the terminal scrollback and the chat sockets.
    await act(async () => {
      buttons.find(b => b.textContent?.trim() === 'Add key')?.click()
    })
    expect(routerMocks.navigate).toHaveBeenCalledWith('/env')
  })

  it('still reconnects while a foreign banner suppresses its message', async () => {
    await renderSidebar()

    await act(async () => {
      gatewayMocks.handlers.get('error')?.({
        payload: { message: 'ANTHROPIC_API_KEY is not set' }
      })
    })
    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })

    // Declining to write the banner must not disable the retry itself.
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
  })

  it('reuses one JSON-RPC client across reconnects so seq replay can fire', async () => {
    // The shared client only asks `session.events.since` for the gap when the
    // instance that recorded the watermarks is the one that redials.
    gatewayMocks.constructed = 0
    await renderSidebar()
    expect(gatewayMocks.constructed).toBe(1)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    // Drop the feed so the banner (and its reconnect button) renders.
    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    const reconnectButton = Array.from(container.querySelectorAll('button')).find(b =>
      /reconnect side panel/i.test(b.textContent ?? '')
    )
    expect(reconnectButton).toBeDefined()
    await act(async () => {
      reconnectButton!.click()
    })

    expect(gatewayMocks.close).toHaveBeenCalled()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(2)
    expect(gatewayMocks.constructed).toBe(1)
  })

  it('clears the reconnect timer and closes the socket on unmount', async () => {
    await renderSidebar()

    await act(async () => {
      FakeWebSocket.instances[0].emit('close', { code: 1006 })
    })
    expect(vi.getTimerCount()).toBeGreaterThan(0)
    // Let the retry dial a second socket so unmount has a live one to close.
    await advance(1_000)
    expect(FakeWebSocket.instances).toHaveLength(2)
    await act(async () => {
      FakeWebSocket.instances[1].emit('open', {})
      FakeWebSocket.instances[1].emit('close', { code: 1006 })
    })
    expect(vi.getTimerCount()).toBeGreaterThan(0)
    // The brief open did not refill the ladder, so this retry is the 2s rung.
    await advance(2_000)
    expect(FakeWebSocket.instances).toHaveLength(3)

    await act(async () => root.unmount())

    expect(FakeWebSocket.instances[2].closed).toBe(true)
    // The pending retry timer must be cleared, not merely neutered by the
    // `unmounting` flag — a live timer keeps the effect closure alive.
    expect(vi.getTimerCount()).toBe(0)

    await advance(60_000)
    expect(FakeWebSocket.instances).toHaveLength(3)
  })
})

describe('ChatSidebar sidecar redial grace (#129393)', () => {
  // The file-wide onState mock replays "open" to every new subscription,
  // which would start a fresh grace window on every rebuild. Capture the
  // handlers instead and drive the exact state sequence of each scenario.
  const stateHandlers: Array<(s: string) => void> = []
  let originalOnState: ((handler: (s: string) => void) => () => void) | undefined

  beforeEach(() => {
    reloadMocks.maybeReloadForLoopbackWsAuthFailure.mockReturnValue(false)
    stateHandlers.length = 0
    originalOnState = gatewayMocks.onState.getMockImplementation()
    gatewayMocks.onState.mockImplementation((handler: (s: string) => void) => {
      stateHandlers.push(handler)
      return () => undefined
    })
    vi.useFakeTimers()
  })

  afterEach(() => {
    gatewayMocks.onState.mockImplementation(originalOnState!)
    vi.useRealTimers()
  })

  // Older subscriptions are unmounted for real (cancelled closure) but the
  // mock keeps them callable, so always drive the latest effect run's
  // redial owner.
  const latestHandler = () => stateHandlers[stateHandlers.length - 1]

  async function renderSidebar() {
    await render(<ChatSidebar channel="chat-1" />)
  }

  /** Advance timers and flush the version-bump rebuild that fires on the tick. */
  async function advance(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })
  }

  it('does not reset the redial budget when a connection opens briefly', async () => {
    await renderSidebar()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    // Every iteration of the #129393 loop passed briefly through `open`
    // before the pending redial tore the socket down. The budget must not
    // reset on those, or it never exhausts and the loop runs forever.
    for (let round = 0; round < 5; round += 1) {
      await act(async () => {
        latestHandler()('open')
        latestHandler()('closed')
      })
      await advance(4_000)
      expect(gatewayMocks.connect).toHaveBeenCalledTimes(2 + round)
    }

    // Budget spent: the next drop gives up instead of redialing.
    await act(async () => {
      latestHandler()('closed')
    })
    await advance(4_000)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(6)
    expect(container?.textContent ?? '').toContain('gave up after 5 attempts')
  })

  it('clears the pending redial timer when the connection opens', async () => {
    await renderSidebar()
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

    // A drop schedules the backoff redial...
    await act(async () => {
      latestHandler()('closed')
    })
    expect(vi.getTimerCount()).toBeGreaterThan(0)

    // ...but the connection comes back up before it fires. The timer must
    // be gone, not left to tear the fresh socket down (#129393).
    await act(async () => {
      latestHandler()('open')
    })

    // Well past the 250ms first-attempt backoff: no version bump, no redial.
    await advance(4_000)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)
  })

  it('resets the redial budget once a connection stays open past the grace window', async () => {
    await renderSidebar()

    // First drop: budget 0 → 1, 250ms backoff.
    await act(async () => {
      latestHandler()('closed')
    })
    await advance(250)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(2)

    // Hold the connection open past the 10s grace window so the budget
    // resets to 0.
    await act(async () => {
      latestHandler()('open')
    })
    await advance(10_000)

    // The next drop backoffs from the start again (250ms, not 500ms).
    await act(async () => {
      latestHandler()('closed')
    })
    await advance(250)
    expect(gatewayMocks.connect).toHaveBeenCalledTimes(3)
  })
})

describe('ChatSidebar sidecar session', () => {
  async function readyWith(payload: Record<string, unknown>) {
    await render(<ChatSidebar channel="chat-1" />)
    await vi.waitFor(() => expect(gatewayMocks.handlers.has('gateway.ready')).toBe(true))
    await act(async () => {
      gatewayMocks.handlers.get('gateway.ready')?.({ type: 'gateway.ready', payload })
    })
  }

  it('creates its throwaway session on the in-process dispatcher', async () => {
    await readyWith({ heartbeat: true })

    await vi.waitFor(() =>
      expect(gatewayMocks.request).toHaveBeenCalledWith('session.create', {
        close_on_disconnect: true,
        source: 'tool'
      })
    )
  })

  it('creates none when the ready frame says session_authority', async () => {
    await readyWith({ heartbeat: true, session_authority: true })
    await act(async () => {
      await Promise.resolve()
    })

    expect(gatewayMocks.request).not.toHaveBeenCalled()
    expect(container.textContent).not.toContain('invalid_params')
  })

  it('drops its ready listener when the connection fails before a ready frame', async () => {
    gatewayMocks.connect.mockRejectedValueOnce(new Error('dial failed'))

    await render(<ChatSidebar channel="chat-1" />)
    await vi.waitFor(() => expect(gatewayMocks.connect).toHaveBeenCalled())
    expect(gatewayMocks.handlers.has('gateway.ready')).toBe(true)
    await act(async () => root.unmount())

    // The effect's cleanup (also run before each redial on the reused client) removes it.
    expect(gatewayMocks.handlers.has('gateway.ready')).toBe(false)
  })

  it.each([
    { code: 4513, reason: 'gateway_unavailable: starting', expectedCopy: /restarting|unavailable/i },
    { code: 4514, reason: 'gateway_lost', expectedCopy: /connection lost.*reconnecting/i }
  ])('auto-redials with clear relay copy on sidecar close $code without showing auth reload', async ({ code, reason, expectedCopy }) => {
    const originalImpl = gatewayMocks.onState.getMockImplementation()
    const stateHandlers: Array<(s: string) => void> = []
    gatewayMocks.onState.mockImplementation((handler: (s: string) => void) => {
      stateHandlers.push(handler)
      return () => undefined
    })
    vi.useFakeTimers()

    try {
      await render(<ChatSidebar channel="chat-1" />)
      expect(gatewayMocks.connect).toHaveBeenCalledTimes(1)

      gatewayMocks.lastSocketClose = { code, reason }
      const redialHandler = stateHandlers[stateHandlers.length - 1]
      await act(async () => {
        redialHandler('closed')
      })

      expect(container.textContent ?? '').toMatch(expectedCopy)
      expect(container.textContent ?? '').not.toContain('Reload page')

      // The retry's connect stalls (ticket mint / dial): the explanation stays up meanwhile.
      gatewayMocks.connect.mockImplementationOnce(() => new Promise<undefined>(() => undefined))
      await act(async () => {
        await vi.advanceTimersByTimeAsync(250)
      })
      expect(gatewayMocks.connect).toHaveBeenCalledTimes(2)
      expect(container.textContent ?? '').toMatch(expectedCopy)

      gatewayMocks.lastSocketClose = null
      const latestRedial = stateHandlers[stateHandlers.length - 1]
      await act(async () => {
        latestRedial('open')
      })
      expect(container.textContent ?? '').not.toMatch(expectedCopy)
    } finally {
      vi.useRealTimers()
      gatewayMocks.onState.mockImplementation(originalImpl!)
    }
  })
})

describe('ChatSidebar reasoning effort live apply', () => {
  beforeEach(() => {
    apiMocks.getModelInfo.mockResolvedValue({
      capabilities: { supports_reasoning: true },
      model: 'test/model'
    })
  })

  async function renderWithReasoningPicker() {
    await render(<ChatSidebar channel="chat-1" />)
    await vi.waitFor(() => expect(reasoningPickerMocks.props?.onChanged).toBeTypeOf('function'))
    return reasoningPickerMocks.props!
  }

  it('drives /reasoning into the live chat when the host accepts PTY input', async () => {
    const onSendPtyCommand = vi.fn(() => true)
    await render(<ChatSidebar channel="chat-1" onSendPtyCommand={onSendPtyCommand} />)
    await vi.waitFor(() => expect(reasoningPickerMocks.props?.onChanged).toBeTypeOf('function'))

    await act(async () => {
      reasoningPickerMocks.props!.onChanged!('none')
    })

    expect(onSendPtyCommand).toHaveBeenCalledWith('/reasoning none')
    expect(container.textContent).toContain('Reasoning effort set to none for this chat.')
    expect(container.textContent).not.toContain('Run /new or refresh')
  })

  it('falls back to the /new-or-reload hint when the chat cannot accept input', async () => {
    const onSendPtyCommand = vi.fn(() => false)
    await render(<ChatSidebar channel="chat-1" onSendPtyCommand={onSendPtyCommand} />)
    await vi.waitFor(() => expect(reasoningPickerMocks.props?.onChanged).toBeTypeOf('function'))

    await act(async () => {
      reasoningPickerMocks.props!.onChanged!('low')
    })

    expect(onSendPtyCommand).toHaveBeenCalledWith('/reasoning low')
    expect(container.textContent).toContain(
      'Reasoning effort set to low. Run /new or refresh the page to apply it to this chat.'
    )
  })

  it('keeps the /new-or-reload hint when no PTY command host is wired', async () => {
    const props = await renderWithReasoningPicker()

    await act(async () => {
      props.onChanged!('medium')
    })

    expect(container.textContent).toContain(
      'Reasoning effort set to medium. Run /new or refresh the page to apply it to this chat.'
    )
  })
})
