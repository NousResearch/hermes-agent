import { audioMessage } from './protocol'

/** WebSocket.OPEN, spelled out so the policy stays testable without a DOM. */
const SOCKET_OPEN = 1

/** ~30 frames / ~600 ms of 20 ms frames: a deeper backlog is stale speech the model would answer late. */
export const UPLINK_BUFFER_BUDGET = 32 * 1024
export const CONTROL_STALL_BYTES = 512 * 1024
export const CONTROL_STALL_MS = 5_000
/** Room echo outlives the last scheduled sample; covers the speaker-to-mic path. */
export const ECHO_TAIL_SEC = 0.35

export interface UplinkSocket {
  readonly bufferedAmount: number
  readonly readyState: number
  send(data: string): void
}

export interface UplinkAudioContext {
  muted: boolean
  paused: boolean
  speakerBargeIn: boolean
  playerPlaying: boolean
  audioTimeSec: number
  playbackEndSec: number
  outputLatencySec: number
}

export type UplinkAudioResult = 'congested' | 'dropped' | 'sent'

const isOpen = (socket: null | UplinkSocket): socket is UplinkSocket => socket?.readyState === SOCKET_OPEN

/**
 * Send policy for one Gemini Live socket. Mic frames are real-time and
 * disposable, so they are shed whenever they would be stale, echo, or queue
 * behind control traffic; control messages (setup, tool responses, text turns,
 * audioStreamEnd) are never shed by policy, and a socket that cannot drain
 * them is reported through `controlStalled` so the session can reconnect.
 */
export class GeminiUplink {
  private dropped = 0
  private socket: null | UplinkSocket = null
  /** First control frame still unflushed; later sends must not push it forward. */
  private controlSentAt: null | number = null
  private aboveSince: null | number = null

  constructor(private readonly now: () => number) {}

  get droppedFrames(): number {
    return this.dropped
  }

  /** `congested` means the frame was live input the user could have been speaking in, shed only by backpressure. */
  sendAudio(socket: null | UplinkSocket, frame: ArrayBuffer, ctx: UplinkAudioContext): UplinkAudioResult {
    this.observe(socket)

    if (!isOpen(socket) || ctx.muted || ctx.paused || this.echoGated(ctx)) {
      this.dropped += 1

      return 'dropped'
    }

    if (socket.bufferedAmount > UPLINK_BUFFER_BUDGET) {
      this.dropped += 1

      return 'congested'
    }

    const message = audioMessage(frame)

    // Mic frames are disposable: a throwing socket sheds this one instead of killing the capture callback.
    try {
      socket.send(message)
    } catch {
      this.dropped += 1

      return 'dropped'
    }

    return 'sent'
  }

  sendControl(socket: null | UplinkSocket, message: string): boolean {
    if (!isOpen(socket)) {
      return false
    }

    this.observe(socket)
    socket.send(message)
    this.controlSentAt ??= this.now()
    this.observe(socket)

    return true
  }

  controlStalled(socket: null | UplinkSocket): boolean {
    this.observe(socket)

    if (this.controlSentAt === null || this.aboveSince === null) {
      return false
    }

    return this.now() - Math.max(this.controlSentAt, this.aboveSince) > CONTROL_STALL_MS
  }

  // Half-duplex fallback for phones: without echo cancellation across the speaker, the mic hears the reply.
  private echoGated(ctx: UplinkAudioContext): boolean {
    if (ctx.speakerBargeIn) {
      return false
    }

    return ctx.playerPlaying || ctx.audioTimeSec < ctx.playbackEndSec + ctx.outputLatencySec + ECHO_TAIL_SEC
  }

  // Tracks how long the buffer has stayed above the stall line; a fully drained buffer ends the pending control wait.
  private observe(socket: null | UplinkSocket): void {
    // A swapped socket has its own queue; the old one's pending wait says nothing about it.
    if (socket !== this.socket) {
      this.socket = socket
      this.aboveSince = null
      this.controlSentAt = null
    }

    if (!isOpen(socket)) {
      this.aboveSince = null
      this.controlSentAt = null

      return
    }

    if (socket.bufferedAmount === 0) {
      this.controlSentAt = null
    }

    if (socket.bufferedAmount <= CONTROL_STALL_BYTES) {
      this.aboveSince = null
    } else if (this.aboveSince === null) {
      this.aboveSince = this.now()
    }
  }
}
