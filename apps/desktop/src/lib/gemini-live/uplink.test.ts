import { describe, expect, it } from 'vitest'

import {
  CONTROL_STALL_BYTES,
  CONTROL_STALL_MS,
  ECHO_TAIL_SEC,
  GeminiUplink,
  UPLINK_BUFFER_BUDGET,
  type UplinkAudioContext,
  type UplinkSocket
} from './uplink'

const OPEN = 1
const CLOSING = 2

class FakeSocket implements UplinkSocket {
  bufferedAmount = 0
  readyState = OPEN
  sent: string[] = []

  send(data: string) {
    this.sent.push(data)
  }
}

const frame = () => new Int16Array([1, -1, 2, -2]).buffer

const ctx = (overrides: Partial<UplinkAudioContext> = {}): UplinkAudioContext => ({
  muted: false,
  paused: false,
  speakerBargeIn: true,
  playerPlaying: false,
  audioTimeSec: 100,
  playbackEndSec: 0,
  outputLatencySec: 0,
  ...overrides
})

function setup() {
  let clock = 0
  const socket = new FakeSocket()
  const uplink = new GeminiUplink(() => clock)

  return {
    socket,
    uplink,
    advance: (ms: number) => {
      clock += ms
    }
  }
}

describe('GeminiUplink.sendAudio', () => {
  it('sheds a frame as dropped when the wire write throws', () => {
    const { socket, uplink } = setup()

    socket.send = () => {
      throw new Error('socket gone')
    }

    expect(uplink.sendAudio(socket, frame(), ctx())).toBe('dropped')
    expect(uplink.droppedFrames).toBe(1)
  })

  it('sends a realtimeInput audio message while open and under budget', () => {
    const { socket, uplink } = setup()

    expect(uplink.sendAudio(socket, frame(), ctx())).toBe('sent')
    expect(socket.sent).toHaveLength(1)

    const audio = JSON.parse(socket.sent[0]).realtimeInput.audio

    expect(audio.mimeType).toBe('audio/pcm;rate=16000')
    expect(audio.data.length).toBeGreaterThan(0)
    expect(uplink.droppedFrames).toBe(0)
  })

  it('sends at exactly the buffer budget and drops one byte over it', () => {
    const { socket, uplink } = setup()

    socket.bufferedAmount = UPLINK_BUFFER_BUDGET
    expect(uplink.sendAudio(socket, frame(), ctx())).toBe('sent')

    socket.bufferedAmount = UPLINK_BUFFER_BUDGET + 1
    expect(uplink.sendAudio(socket, frame(), ctx())).toBe('congested')
    expect(socket.sent).toHaveLength(1)
    expect(uplink.droppedFrames).toBe(1)
  })

  it('drops and counts frames while muted or paused', () => {
    const { socket, uplink } = setup()

    expect(uplink.sendAudio(socket, frame(), ctx({ muted: true }))).toBe('dropped')
    expect(uplink.sendAudio(socket, frame(), ctx({ paused: true }))).toBe('dropped')
    expect(socket.sent).toEqual([])
    expect(uplink.droppedFrames).toBe(2)
  })

  it('drops and counts frames without a socket or when it is not OPEN', () => {
    const { socket, uplink } = setup()

    socket.readyState = CLOSING

    expect(uplink.sendAudio(null, frame(), ctx())).toBe('dropped')
    expect(uplink.sendAudio(socket, frame(), ctx())).toBe('dropped')
    expect(socket.sent).toEqual([])
    expect(uplink.droppedFrames).toBe(2)
  })
})

describe('GeminiUplink echo gate', () => {
  it('drops while the player is playing when speaker barge-in is off', () => {
    const { socket, uplink } = setup()

    expect(uplink.sendAudio(socket, frame(), ctx({ speakerBargeIn: false, playerPlaying: true }))).toBe('dropped')
    expect(uplink.droppedFrames).toBe(1)
  })

  it('keeps dropping until playbackEnd + outputLatency + the echo tail has passed', () => {
    const { socket, uplink } = setup()
    const gated = { speakerBargeIn: false, playbackEndSec: 10, outputLatencySec: 0.1 }
    const release = 10 + 0.1 + ECHO_TAIL_SEC

    expect(uplink.sendAudio(socket, frame(), ctx({ ...gated, audioTimeSec: release - 0.01 }))).toBe('dropped')
    expect(uplink.sendAudio(socket, frame(), ctx({ ...gated, audioTimeSec: release + 0.01 }))).toBe('sent')
    expect(socket.sent).toHaveLength(1)
  })

  it('sends through playback when speaker barge-in is allowed', () => {
    const { socket, uplink } = setup()

    const playing = ctx({ speakerBargeIn: true, playerPlaying: true, audioTimeSec: 10, playbackEndSec: 10.2 })

    expect(uplink.sendAudio(socket, frame(), playing)).toBe('sent')
    expect(uplink.droppedFrames).toBe(0)
  })
})

describe('GeminiUplink.sendControl', () => {
  it('ignores the audio budget and sends at 600 KiB buffered', () => {
    const { socket, uplink } = setup()

    socket.bufferedAmount = 600 * 1024

    expect(uplink.sendControl(socket, '{"clientContent":{}}')).toBe(true)
    expect(socket.sent).toEqual(['{"clientContent":{}}'])
    expect(uplink.droppedFrames).toBe(0)
  })

  it('returns false and sends nothing when the socket is not OPEN', () => {
    const { socket, uplink } = setup()

    socket.readyState = CLOSING

    expect(uplink.sendControl(socket, '{}')).toBe(false)
    expect(uplink.sendControl(null, '{}')).toBe(false)
    expect(socket.sent).toEqual([])
  })
})

describe('GeminiUplink.controlStalled', () => {
  it('is false before any control send, however full the buffer is', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    expect(uplink.controlStalled(socket)).toBe(false)
    advance(CONTROL_STALL_MS * 3)
    expect(uplink.controlStalled(socket)).toBe(false)
  })

  it('turns true only after more than 5 s continuously above 512 KiB since a control send', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')

    advance(CONTROL_STALL_MS)
    expect(uplink.controlStalled(socket)).toBe(false)

    advance(1)
    expect(uplink.controlStalled(socket)).toBe(true)
  })

  it('restarts the clock when the buffer dips back under the line', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')
    advance(4_000)
    expect(uplink.controlStalled(socket)).toBe(false)

    socket.bufferedAmount = CONTROL_STALL_BYTES
    expect(uplink.controlStalled(socket)).toBe(false)

    advance(4_000)
    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    expect(uplink.controlStalled(socket)).toBe(false)

    advance(4_000)
    expect(uplink.controlStalled(socket)).toBe(false)

    advance(1_001)
    expect(uplink.controlStalled(socket)).toBe(true)
  })

  it('keeps the clock on the first pending control frame across repeated sends', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1

    for (let i = 0; i < 6; i += 1) {
      uplink.sendControl(socket, '{}')
      advance(1_000)
    }

    expect(uplink.controlStalled(socket)).toBe(true)
    expect(socket.sent).toHaveLength(6)
  })

  it('restarts after the buffer fully drains', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')
    advance(CONTROL_STALL_MS + 1)
    socket.bufferedAmount = 0
    expect(uplink.controlStalled(socket)).toBe(false)

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')
    advance(CONTROL_STALL_MS)
    expect(uplink.controlStalled(socket)).toBe(false)
  })

  it('does not carry a stall over to a swapped socket', () => {
    const { advance, socket, uplink } = setup()
    const next = new FakeSocket()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')
    advance(CONTROL_STALL_MS + 1)

    next.bufferedAmount = CONTROL_STALL_BYTES + 1
    expect(uplink.controlStalled(next)).toBe(false)
    uplink.sendControl(next, '{}')
    expect(uplink.controlStalled(next)).toBe(false)
  })

  it('is false for a closed or missing socket', () => {
    const { advance, socket, uplink } = setup()

    socket.bufferedAmount = CONTROL_STALL_BYTES + 1
    uplink.sendControl(socket, '{}')
    advance(CONTROL_STALL_MS + 1)
    socket.readyState = CLOSING

    expect(uplink.controlStalled(socket)).toBe(false)
    expect(uplink.controlStalled(null)).toBe(false)
  })
})
