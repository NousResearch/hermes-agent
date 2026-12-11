import { classifyClose, type GeminiCloseClass, setupMessage } from './protocol'
import type { UplinkSocket } from './uplink'

/** WebSocket.OPEN, spelled out so the socket stays testable without a DOM. */
const SOCKET_OPEN = 1
const NORMAL_CLOSURE = 1000

export type SetupFailureKind = GeminiCloseClass

/** A socket that never reached `setupComplete`. Its message is fixed text: the close reason can echo the
 *  vendor's wording and the URL carries the bearer token, so neither is ever copied into an error. */
export class SocketSetupError extends Error {
  readonly kind: SetupFailureKind

  constructor(kind: SetupFailureKind, message: string) {
    super(message)
    this.name = 'SocketSetupError'
    this.kind = kind
  }
}

export function isSetupFailure(error: unknown, kind: SetupFailureKind): error is SocketSetupError {
  return error instanceof SocketSetupError && error.kind === kind
}

const SETUP_FAILURE_MESSAGES: Record<SetupFailureKind, string> = {
  'expired-handle': 'Gemini Live no longer has the session to resume.',
  refused: 'Gemini Live refused the connection.',
  retryable: 'Gemini Live closed the connection before it was ready.'
}

const OPEN_FAILED = 'Could not open the Gemini Live connection.'
const SEND_FAILED = 'Could not send to the Gemini Live connection.'
const SETUP_SEND_FAILED = 'Could not start the Gemini Live setup.'

/** The constructor's error can embed the tokenized URL, so it is replaced here, at the credential boundary,
 *  by fixed text with no `cause`. */
function openWebSocket(options: GeminiSocketOptions): WebSocket {
  try {
    return new options.WebSocketCtor(options.url)
  } catch {
    throw new Error(OPEN_FAILED)
  }
}

export interface GeminiSocketOptions {
  WebSocketCtor: typeof WebSocket
  /** Carries the bearer token: never log it. */
  url: string
  model: string
  /** The token was minted for a resume handle, which is what makes an "expired session" close actionable. */
  sentResumeHandle: boolean
  setupTimeoutMs: number
  onMessage: (socket: GeminiSocket, data: unknown) => void
  /** Only closes after `setupComplete`; an earlier close rejects `whenReady`. */
  onClose: (socket: GeminiSocket, code: number, reason: string) => void
}

/**
 * One Gemini Live WebSocket and its setup handshake. `whenReady` settles on the session's
 * `setupComplete` (the session calls `markReady`) or rejects with a `SocketSetupError` on a close or
 * timeout before it. `detach` makes every later event from this socket inert, which is how a replaced
 * socket is retired without its stale frames reaching the session.
 */
export class GeminiSocket {
  readonly ws: WebSocket
  readonly sentResumeHandle: boolean
  readonly whenReady: Promise<void>
  /** The send surface the uplink uses: a failed `send` is replaced by fixed text with no cause, because the
   *  platform's error can describe the endpoint. */
  readonly wire: UplinkSocket
  private isReady = false
  private isDead = false
  private timer: null | ReturnType<typeof setTimeout> = null
  private resolveReady: () => void = () => undefined
  private rejectReady: (error: SocketSetupError) => void = () => undefined

  constructor(private readonly options: GeminiSocketOptions) {
    this.sentResumeHandle = options.sentResumeHandle
    this.whenReady = new Promise<void>((resolve, reject) => {
      this.resolveReady = resolve
      this.rejectReady = reject
    })
    // Every awaiter observes the rejection; this only stops a socket nobody awaits (cancelled) from
    // being reported as an unhandled rejection too.
    this.whenReady.catch(() => undefined)

    this.ws = openWebSocket(options)
    const ws = this.ws

    this.wire = {
      get bufferedAmount() {
        return ws.bufferedAmount
      },
      get readyState() {
        return ws.readyState
      },
      send: data => {
        try {
          ws.send(data)
        } catch {
          throw new Error(SEND_FAILED)
        }
      }
    }
    this.ws.binaryType = 'arraybuffer'
    this.ws.onopen = () => this.sendSetup()
    this.ws.onmessage = event => options.onMessage(this, event.data)
    this.ws.onclose = event => this.handleClose(event.code, event.reason)
    this.timer = globalThis.setTimeout(() => this.handleTimeout(), options.setupTimeoutMs)
  }

  get ready(): boolean {
    return this.isReady
  }

  get dead(): boolean {
    return this.isDead
  }

  get open(): boolean {
    return this.ws.readyState === SOCKET_OPEN
  }

  markReady(): void {
    if (this.isReady || this.isDead) {
      return
    }

    this.isReady = true
    this.clearTimer()
    this.resolveReady()
  }

  /** Retires the socket without closing it; no event from it reaches the session afterwards. */
  detach(): void {
    if (this.isDead) {
      return
    }

    this.isDead = true
    this.clearTimer()
    this.ws.onopen = null
    this.ws.onmessage = null
    this.ws.onclose = null

    if (!this.isReady) {
      this.rejectReady(new SocketSetupError('retryable', 'The Gemini Live connection was abandoned.'))
    }
  }

  close(): void {
    this.detach()
    this.ws.close(NORMAL_CLOSURE)
  }

  private sendSetup(): void {
    try {
      this.ws.send(setupMessage(this.options.model))
    } catch {
      // The raw error is dropped: it may describe the endpoint.
      this.rejectReady(new SocketSetupError('retryable', SETUP_SEND_FAILED))
      this.close()
    }
  }

  private handleClose(code: number, reason: string): void {
    if (this.isDead) {
      return
    }

    if (this.isReady) {
      this.isDead = true
      this.options.onClose(this, code, reason)

      return
    }

    const kind = classifyClose(code, reason, this.sentResumeHandle, true)

    // Reject before detaching: detach would settle `whenReady` with the generic kind first.
    this.rejectReady(new SocketSetupError(kind, SETUP_FAILURE_MESSAGES[kind]))
    this.detach()
  }

  private handleTimeout(): void {
    this.timer = null

    if (this.isReady || this.isDead) {
      return
    }

    this.rejectReady(new SocketSetupError('retryable', 'Gemini Live did not finish setting up in time.'))
    this.close()
  }

  private clearTimer(): void {
    if (this.timer !== null) {
      globalThis.clearTimeout(this.timer)
      this.timer = null
    }
  }
}
