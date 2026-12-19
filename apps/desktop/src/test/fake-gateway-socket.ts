type Listener = (ev: unknown) => void

// Minimal WebSocket stand-in implementing only what json-rpc-gateway.connect()
// touches: readyState, add/removeEventListener('open'|'error'|'close'), close().
export class FakeWebSocket {
  static OPEN = 1
  static CLOSED = 3
  // Flipped by the test: 'open' = next socket connects; 'fail' = next socket
  // errors (a dead remote). Mirrors a VPS going away after the first connect.
  static mode: 'open' | 'fail' = 'open'
  static instances: FakeWebSocket[] = []
  // Ping behavior: 'pong' answers with a healthy pong frame; 'silent' swallows
  // the request (the half-open-socket simulation — connection looks OPEN but
  // every RPC hangs until its per-call timeout); 'method-not-found' answers
  // the JSON-RPC error a PRE-ping backend returns (a healthy, version-skewed
  // response that must NOT trigger a reconnect).
  static pingMode: 'pong' | 'silent' | 'method-not-found' = 'pong'
  // Handshake latency (a remote's TCP + TLS + upgrade + gateway.ready), in fake-timer ms.
  static openDelayMs = 0
  // The next socket's gateway.ready payload (e.g. a `replay_epoch` naming the server process).
  static readyPayload: Record<string, unknown> = {}
  // What a current owner's `client.capabilities` answer carries besides `server_requests`. null = the fake
  // never answers it (a peer older than the handshake). A test that needs an owner that filters prompt
  // history sets `{ canonical_prompt_history_filter: true }` and restores null when it ends.
  static capabilities: Record<string, unknown> | null = null

  readyState = 0
  private listeners: Record<string, Set<Listener>> = {}

  constructor(public url: string) {
    FakeWebSocket.instances.push(this)
    const willOpen = FakeWebSocket.mode === 'open'
    const payload = FakeWebSocket.readyPayload
    // Resolve on the next microtask/macrotask so connect()'s promise wiring is
    // in place before open/error fires (matches real async socket handshake).
    setTimeout(() => {
      if (willOpen) {
        this.readyState = FakeWebSocket.OPEN
        this.emit('open', {})
        // A real gateway's first frame after accept; empty = a legacy (non-authority) peer.
        this.emit('message', {
          data: JSON.stringify({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload } })
        })
      } else {
        this.readyState = FakeWebSocket.CLOSED
        this.emit('error', {})
      }
    }, FakeWebSocket.openDelayMs)
  }

  addEventListener(type: string, fn: Listener) {
    ;(this.listeners[type] ??= new Set()).add(fn)
  }

  removeEventListener(type: string, fn: Listener) {
    this.listeners[type]?.delete(fn)
  }

  close() {
    this.readyState = FakeWebSocket.CLOSED
    this.emit('close', {})
  }

  // Force-drop an open socket, as a sleeping laptop / restarted remote would.
  // `code` = a close frame the server sent (e.g. 1011); none = the link died (1006).
  drop(code?: number) {
    this.readyState = FakeWebSocket.CLOSED
    this.emit('close', code === undefined ? {} : { code, reason: '' })
  }

  send(data: string) {
    let frame: { id?: unknown; method?: string }

    try {
      frame = JSON.parse(data) as { id?: unknown; method?: string }
    } catch {
      return
    }

    if (frame.method === 'client.capabilities' && FakeWebSocket.capabilities) {
      this.emit('message', {
        data: JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          result: { server_requests: [], ...FakeWebSocket.capabilities }
        })
      })

      return
    }

    // `ping` for tests calling it directly; the liveness probe sends `gateway.ping`.
    if (frame.method !== 'ping' && frame.method !== 'gateway.ping') {
      return
    }

    if (FakeWebSocket.pingMode === 'pong') {
      this.emit('message', {
        data: JSON.stringify({ jsonrpc: '2.0', id: frame.id, result: { pong: true } })
      })
    } else if (FakeWebSocket.pingMode === 'method-not-found') {
      this.emit('message', {
        data: JSON.stringify({
          jsonrpc: '2.0',
          id: frame.id,
          error: { code: -32601, message: 'Method not found' }
        })
      })
    }
    // 'silent': swallow — a healthy socket answers, a half-open one never does.
  }

  private emit(type: string, ev: unknown) {
    for (const fn of this.listeners[type] ?? []) {
      fn(ev)
    }
  }
}
