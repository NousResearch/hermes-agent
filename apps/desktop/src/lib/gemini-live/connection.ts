import type { LiveHistoryMessage } from '@/lib/voice-live'

import { GeminiHandoff } from './handoff'
import { classifyClose, type GeminiLiveTokenResponse, socketUrl } from './protocol'
import { GeminiSocket } from './socket'
import type { UplinkSocket } from './uplink'

const DEFAULT_SETUP_TIMEOUT_MS = 15_000

export const SESSION_LOST =
  'Gemini Live lost this conversation on its side. Press the voice button again to start a new conversation.'
export const CONNECTION_REFUSED = 'Gemini Live refused the connection.'
const SOCKET_OPEN_FAILED = 'Could not open the Gemini Live connection.'

/** A fresh connection carries history; a resumed one only its handle, never both. */
export type TokenRequest = { history: LiveHistoryMessage[] } | { resume_handle: string }

export interface ConnectionHost {
  mint(body: TokenRequest): Promise<GeminiLiveTokenResponse>
  finished(): boolean
  /** The conversation so far, to seed a connection that has no handle. */
  freshHistory(): LiveHistoryMessage[]
  onMessage(socket: GeminiSocket, data: unknown): void
  /** The replacement completed setup and is about to serve: invalidate everything tied to the old socket. */
  beforeSwap(): void
  /** A socket started serving (first one or a swapped-in replacement): reset per-socket turn state. */
  onServing(): void
  fail(message: string, reason: string): void
  finish(reason: string): void
}

export interface ConnectionOptions {
  WebSocketCtor?: typeof WebSocket | undefined
  setupTimeoutMs?: number | undefined
}

/**
 * The session's sockets: the serving one, the replacement being set up beside it, the resume handles and
 * the socket generation. A `goAway`, an unexpected close and a control stall all end in the same
 * replacement (`handoff.ts`); the old socket keeps serving until the new one completes setup, and the
 * swap is synchronous. A handle reported by the replacement is only a candidate until the swap.
 */
export class SessionConnection {
  private serving: GeminiSocket | null = null
  private pending: GeminiSocket | null = null
  private committedHandle: null | string = null
  private candidateHandle: null | string = null
  private socketGeneration = 0
  private readonly handoff: GeminiHandoff

  constructor(
    private readonly host: ConnectionHost,
    private readonly options: ConnectionOptions
  ) {
    this.handoff = new GeminiHandoff(
      {
        dropHandle: () => {
          this.committedHandle = null
          this.candidateHandle = null
        },
        exhausted: () => {
          // A healthy old socket keeps serving until it closes; only a session with nothing left ends.
          if (!this.serving?.open) {
            this.host.finish('connection_lost')
          }
        },
        hasHandle: () => this.committedHandle !== null,
        openFresh: () => this.openReplacement({ history: this.host.freshHistory() }, false),
        openResumed: () => this.openResumed(),
        refused: afterExpiredHandle =>
          this.host.fail(afterExpiredHandle ? SESSION_LOST : CONNECTION_REFUSED, 'refused')
      },
      { clearTimer: id => globalThis.clearTimeout(id), setTimer: (fn, ms) => globalThis.setTimeout(fn, ms) }
    )
  }

  get current(): GeminiSocket | null {
    return this.serving
  }

  get generation(): number {
    return this.socketGeneration
  }

  /** The serving socket's wire, or null until it has completed setup. */
  readyWire(): null | UplinkSocket {
    return this.serving?.ready ? this.serving.wire : null
  }

  /** Only the serving, ready socket may drive the session; setup and resumption frames are the exception. */
  serves(socket: GeminiSocket): boolean {
    return socket === this.serving && socket.ready
  }

  /** Opens the first socket and resolves at its `setupComplete`. */
  async open(token: GeminiLiveTokenResponse): Promise<void> {
    const socket = this.openSocket(token, false)

    this.serving = socket
    await socket.whenReady
  }

  onSetupComplete(socket: GeminiSocket): void {
    if (socket.ready) {
      return
    }

    socket.markReady()

    if (socket === this.pending) {
      this.swapTo(socket)
    } else if (socket === this.serving) {
      this.host.onServing()
    }
  }

  onResumptionUpdate(socket: GeminiSocket, newHandle: null | string, resumable: boolean): void {
    if (!resumable || !newHandle) {
      return
    }

    if (socket === this.pending) {
      this.candidateHandle = newHandle
    } else if (socket === this.serving) {
      this.committedHandle = newHandle
    }
  }

  onGoAway(socket: GeminiSocket): void {
    if (socket === this.serving) {
      this.handoff.begin()
    }
  }

  /** A ready socket closed. Only the serving one matters; a refusal ends the session, anything else recovers. */
  onClosed(socket: GeminiSocket, code: number, reason: string): void {
    if (socket !== this.serving) {
      return
    }

    this.serving = null

    if (classifyClose(code, reason, false, false) === 'refused') {
      this.host.fail(CONNECTION_REFUSED, 'refused')

      return
    }

    this.recover()
  }

  /** The audio lifecycle found the socket gone (e.g. after the tab was frozen). */
  reconnect(): void {
    if (!this.serving?.open && !this.handoff.running) {
      this.retire()
      this.recover()
    }
  }

  /** The serving socket accepts nothing: only a new one, resumed from the handle, gets control traffic out. */
  replaceStalled(): void {
    this.retire()
    this.recover()
  }

  close(): void {
    this.handoff.cancel()
    this.pending?.close()
    this.serving?.close()
  }

  private retire(): void {
    this.serving?.close()
    this.serving = null
  }

  /** A lost socket is replaced when a resume handle exists; otherwise the conversation cannot continue. */
  private recover(): void {
    if (this.handoff.running) {
      return
    }

    if (this.committedHandle) {
      this.handoff.begin()
    } else {
      this.host.finish('connection_lost')
    }
  }

  /** Synchronous on purpose: no old-socket frame may slip in between the checks and the swap. */
  private swapTo(socket: GeminiSocket): void {
    // Withdraw first: call ids are resolved against the generation that is current when the call is made.
    this.host.beforeSwap()
    this.socketGeneration += 1
    this.serving?.close()
    this.serving = socket
    this.pending = null
    // A resumed replacement without a newer handle keeps the committed one; a fresh one has none until reported.
    this.committedHandle = this.candidateHandle ?? (socket.sentResumeHandle ? this.committedHandle : null)
    this.candidateHandle = null
    this.host.onServing()
  }

  private async openResumed(): Promise<void> {
    const handle = this.committedHandle

    if (!handle) {
      throw new Error('No Gemini Live resumption handle')
    }

    await this.openReplacement({ resume_handle: handle }, true)
  }

  /** Resolves once the replacement is set up AND swapped in (the swap runs inside its `setupComplete`). */
  private async openReplacement(body: TokenRequest, sentResumeHandle: boolean): Promise<void> {
    const token = await this.host.mint(body)

    if (this.host.finished()) {
      return
    }

    this.candidateHandle = null

    const socket = this.openSocket(token, sentResumeHandle)

    this.pending = socket

    try {
      await socket.whenReady
    } catch (error) {
      if (this.pending === socket) {
        this.pending = null
        this.candidateHandle = null
      }

      throw error
    }
  }

  /** The credential boundary: the URL carries the bearer token, so nothing thrown by building or opening the
   *  socket may leave here except fixed text with no `cause`. */
  private openSocket(token: GeminiLiveTokenResponse, sentResumeHandle: boolean): GeminiSocket {
    try {
      return new GeminiSocket({
        WebSocketCtor: this.options.WebSocketCtor ?? WebSocket,
        model: token.model,
        onClose: (socket, code, reason) => this.onClosed(socket, code, reason),
        onMessage: (socket, data) => this.host.onMessage(socket, data),
        sentResumeHandle,
        setupTimeoutMs: this.options.setupTimeoutMs ?? DEFAULT_SETUP_TIMEOUT_MS,
        url: socketUrl(token)
      })
    } catch {
      throw new Error(SOCKET_OPEN_FAILED)
    }
  }
}
