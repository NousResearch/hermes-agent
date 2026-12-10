import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { startPcmCapture } from './capture'

vi.mock('./capture-processor.ts?worker&url', () => ({ default: 'blob:hermes-live-capture' }))

const FRAME_BYTES = 640

class FakeWorkletNode {
  static instances: FakeWorkletNode[] = []
  connected = false
  port = {
    onmessage: null as ((event: MessageEvent<ArrayBuffer>) => void) | null,
    closed: false,
    close: () => {
      this.port.closed = true
    }
  }

  constructor(
    readonly context: unknown,
    readonly name: string
  ) {
    FakeWorkletNode.instances.push(this)
  }

  connect() {
    this.connected = true
  }
  disconnect() {
    this.connected = false
  }
}

function fakeGraphNode() {
  return { connected: false, connect: vi.fn(), disconnect: vi.fn() }
}

function setup(audioWorklet?: { addModule: () => Promise<void> }) {
  const source = fakeGraphNode()
  const sink = Object.assign(fakeGraphNode(), { gain: { value: 1 } })
  const processor = Object.assign(fakeGraphNode(), { onaudioprocess: null as ((event: unknown) => void) | null })
  const track = { stop: vi.fn() }
  const stream = { getTracks: () => [track] } as unknown as MediaStream

  const context = {
    sampleRate: 48_000,
    destination: {},
    audioWorklet,
    createMediaStreamSource: vi.fn(() => source),
    createGain: vi.fn(() => sink),
    createScriptProcessor: vi.fn(() => processor)
  } as unknown as AudioContext

  return { context, stream, source, sink, processor, track }
}

function processBlock(processor: { onaudioprocess: ((event: unknown) => void) | null }, samples: Float32Array) {
  processor.onaudioprocess?.({ inputBuffer: { numberOfChannels: 1, getChannelData: () => samples } })
}

function sine(length: number, offset: number, rate: number): Float32Array {
  return Float32Array.from({ length }, (_, index) => 0.5 * Math.sin((2 * Math.PI * 1_000 * (index + offset)) / rate))
}

beforeEach(() => {
  FakeWorkletNode.instances = []
  vi.stubGlobal('AudioWorkletNode', FakeWorkletNode)
})
afterEach(() => vi.unstubAllGlobals())

describe('startPcmCapture with an audio worklet', () => {
  it('loads the capture module and turns worklet frames into onFrame calls', async () => {
    const addModule = vi.fn(async () => undefined)
    const capture = setup({ addModule })
    const onFrame = vi.fn()

    const result = await startPcmCapture(capture.context, capture.stream, onFrame)
    const [node] = FakeWorkletNode.instances
    const frame = new ArrayBuffer(FRAME_BYTES)
    node.port.onmessage!({ data: frame } as MessageEvent<ArrayBuffer>)

    expect(result.mode).toBe('worklet')
    expect(addModule).toHaveBeenCalledWith('blob:hermes-live-capture')
    expect(node.name).toBe('hermes-live-capture')
    expect(capture.source.connect).toHaveBeenCalledWith(node)
    expect(capture.context.createScriptProcessor).not.toHaveBeenCalled()
    expect(onFrame).toHaveBeenCalledExactlyOnceWith(frame)
  })

  it('keeps the capture graph silent: the sink has zero gain', async () => {
    const capture = setup({ addModule: async () => undefined })

    await startPcmCapture(capture.context, capture.stream, vi.fn())

    expect(capture.sink.gain.value).toBe(0)
    expect(capture.sink.connect).toHaveBeenCalledWith(capture.context.destination)
  })

  it('disconnects every node on stop, ignores late frames and never stops the microphone tracks', async () => {
    const capture = setup({ addModule: async () => undefined })
    const onFrame = vi.fn()
    const result = await startPcmCapture(capture.context, capture.stream, onFrame)
    const [node] = FakeWorkletNode.instances
    const deliver = node.port.onmessage!

    result.stop()
    result.stop()
    deliver({ data: new ArrayBuffer(FRAME_BYTES) } as MessageEvent<ArrayBuffer>)

    expect(node.connected).toBe(false)
    expect(node.port.closed).toBe(true)
    expect(capture.source.disconnect).toHaveBeenCalledTimes(1)
    expect(capture.sink.disconnect).toHaveBeenCalledTimes(1)
    expect(onFrame).not.toHaveBeenCalled()
    expect(capture.track.stop).not.toHaveBeenCalled()
  })
})

describe('startPcmCapture fallback', () => {
  it('falls back to a ScriptProcessor when the worklet module is refused', async () => {
    const capture = setup({ addModule: () => Promise.reject(new Error('blocked by CSP')) })

    const result = await startPcmCapture(capture.context, capture.stream, vi.fn())

    expect(result.mode).toBe('script-processor')
    expect(FakeWorkletNode.instances).toHaveLength(0)
    expect(capture.context.createScriptProcessor).toHaveBeenCalledWith(4096, 1, 1)
  })

  it('falls back when the browser has no audioWorklet at all', async () => {
    const capture = setup(undefined)

    const result = await startPcmCapture(capture.context, capture.stream, vi.fn())

    expect(result.mode).toBe('script-processor')
    expect(FakeWorkletNode.instances).toHaveLength(0)
  })

  it('emits exact 640-byte frames at the 16 kHz rate from 48 kHz blocks', async () => {
    const capture = setup(undefined)
    const frames: ArrayBuffer[] = []
    await startPcmCapture(capture.context, capture.stream, frame => frames.push(frame))

    processBlock(capture.processor, sine(4096, 0, 48_000))
    processBlock(capture.processor, sine(4096, 4096, 48_000))

    const expectedFrames = (8192 * 16_000) / 48_000 / 320

    expect(frames.length).toBeGreaterThan(0)
    expect(Math.abs(frames.length - expectedFrames)).toBeLessThanOrEqual(1)
    expect(frames.every(frame => frame.byteLength === FRAME_BYTES)).toBe(true)
    expect(capture.processor.connect).toHaveBeenCalledWith(capture.sink)
  })

  it('disconnects on stop, ignores later audio and never stops the microphone tracks', async () => {
    const capture = setup(undefined)
    const onFrame = vi.fn()
    const result = await startPcmCapture(capture.context, capture.stream, onFrame)

    result.stop()
    result.stop()
    processBlock(capture.processor, sine(4096, 0, 48_000))

    expect(capture.processor.onaudioprocess).toBeNull()
    expect(capture.processor.disconnect).toHaveBeenCalledTimes(1)
    expect(capture.source.disconnect).toHaveBeenCalledTimes(1)
    expect(capture.sink.disconnect).toHaveBeenCalledTimes(1)
    expect(onFrame).not.toHaveBeenCalled()
    expect(capture.track.stop).not.toHaveBeenCalled()
  })
})
