import { decodeServerFrame, type GeminiServerEvent, serverEvents } from './protocol'
import type { GeminiSocket } from './socket'

/** What a frame knew when it arrived, before its (possibly async) decode. */
export interface FrameIngress {
  /** The owner's local-silence epoch at ingress: audio decoded under an older epoch predates a manual
   *  Interrupt or a pause and must never play. */
  readonly epoch: number
  /** Set by an `interrupted` event: later audio parts of the SAME frame belong to the cancelled turn. */
  audioDropped: boolean
}

export interface FrameChainHost {
  epoch(): number
  finished(): boolean
  dispatch(socket: GeminiSocket, event: GeminiServerEvent, frame: FrameIngress): void
  /** After every event of one frame ran: the safe point to pump queued results. */
  frameDone(): void
  onError(message: string): void
}

/** `sessionResumptionUpdate` first, so a `goAway` in the same frame hands off with the freshest handle. */
function inFrameOrder(events: GeminiServerEvent[]): GeminiServerEvent[] {
  return [
    ...events.filter(event => event.type === 'resumptionUpdate'),
    ...events.filter(event => event.type !== 'resumptionUpdate')
  ]
}

/**
 * Orders every socket frame through ONE promise chain so a slow Blob decode can never reorder two messages,
 * and stamps each frame with the owner's epoch before the decode starts.
 */
export class FrameChain {
  private chain: Promise<void> = Promise.resolve()

  constructor(private readonly host: FrameChainHost) {}

  enqueue(socket: GeminiSocket, data: unknown): void {
    const frame: FrameIngress = { audioDropped: false, epoch: this.host.epoch() }

    this.chain = this.chain
      .then(() => this.process(socket, data, frame))
      // Fixed text: a decode error can quote the frame.
      .catch(() => this.host.onError('Gemini Live message handling failed'))
  }

  private async process(socket: GeminiSocket, data: unknown, frame: FrameIngress): Promise<void> {
    if (socket.dead) {
      return
    }

    const message = await decodeServerFrame(data)

    if (!message || socket.dead || this.host.finished()) {
      return
    }

    for (const event of inFrameOrder(serverEvents(message))) {
      this.host.dispatch(socket, event, frame)
    }

    this.host.frameDone()
  }
}
