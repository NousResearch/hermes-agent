import processorUrl from './capture-processor.ts?worker&url'
import { Pcm16Framer } from './pcm'
import { downmixToMono, LIVE_CAPTURE_RATE, StreamingDownsampler } from './resampler'

export type PcmCaptureMode = 'script-processor' | 'worklet'

export interface PcmCapture {
  readonly mode: PcmCaptureMode
  /** Disconnects the capture graph. The microphone tracks stay live: the caller owns the stream. */
  stop: () => void
}

type FrameHandler = (frame: ArrayBuffer) => void

const WORKLET_NAME = 'hermes-live-capture'
// Large enough for a busy main thread to keep up without dropping blocks, at ~85 ms of uplink latency (48 kHz).
const SCRIPT_PROCESSOR_BLOCK = 4096

// One addModule per context: repeat starts on a reused context would otherwise re-fetch and re-register the module.
const moduleLoads = new WeakMap<AudioContext, Promise<void>>()

function loadWorkletModule(context: AudioContext): Promise<void> {
  const cached = moduleLoads.get(context)

  if (cached) {
    return cached
  }

  const load = context.audioWorklet.addModule(processorUrl)
  moduleLoads.set(context, load)
  // Only a refused module is retried; a later AudioWorkletNode failure leaves the registration valid.
  load.catch(() => {
    if (moduleLoads.get(context) === load) {
      moduleLoads.delete(context)
    }
  })

  return load
}

async function createWorkletNode(context: AudioContext): Promise<AudioWorkletNode | null> {
  if (!context.audioWorklet) {
    return null
  }

  try {
    await loadWorkletModule(context)

    return new AudioWorkletNode(context, WORKLET_NAME, {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1]
    })
  } catch {
    // Older WebKit and strict-CSP hosts refuse worklet modules; the ScriptProcessor path still captures.
    return null
  }
}

function startWorklet(
  node: AudioWorkletNode,
  source: MediaStreamAudioSourceNode,
  sink: GainNode,
  onFrame: FrameHandler
): () => void {
  let stopped = false

  node.port.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
    if (!stopped) {
      onFrame(data)
    }
  }
  source.connect(node)
  node.connect(sink)

  return () => {
    stopped = true
    node.port.onmessage = null

    try {
      node.port.postMessage('stop')
    } catch {
      // The port may already be closed; the node is disconnected below either way.
    }

    node.port.close()
    node.disconnect()
  }
}

function startScriptProcessor(
  context: AudioContext,
  source: MediaStreamAudioSourceNode,
  sink: GainNode,
  onFrame: FrameHandler
): () => void {
  // createScriptProcessor is deprecated but is the only capture path on browsers without usable worklets.
  const node = context.createScriptProcessor(SCRIPT_PROCESSOR_BLOCK, 1, 1)
  const downsampler = new StreamingDownsampler(context.sampleRate, LIVE_CAPTURE_RATE)
  const framer = new Pcm16Framer()

  node.onaudioprocess = ({ inputBuffer }: AudioProcessingEvent) => {
    const channels = Array.from({ length: inputBuffer.numberOfChannels }, (_, index) =>
      inputBuffer.getChannelData(index)
    )

    for (const frame of framer.push(downsampler.process(downmixToMono(channels)))) {
      onFrame(frame)
    }
  }
  source.connect(node)
  node.connect(sink)

  return () => {
    node.onaudioprocess = null
    node.disconnect()
  }
}

/** Streams the microphone as 16 kHz mono PCM16LE frames of 320 samples (640 bytes, 20 ms). */
export async function startPcmCapture(
  context: AudioContext,
  stream: MediaStream,
  onFrame: FrameHandler
): Promise<PcmCapture> {
  const workletNode = await createWorkletNode(context)
  const source = context.createMediaStreamSource(stream)
  // Some engines only pull a node that reaches the destination; a zero gain keeps the mic off the speakers.
  const sink = context.createGain()
  sink.gain.value = 0
  sink.connect(context.destination)

  const mode: PcmCaptureMode = workletNode ? 'worklet' : 'script-processor'
  const stopNode = workletNode
    ? startWorklet(workletNode, source, sink, onFrame)
    : startScriptProcessor(context, source, sink, onFrame)
  let stopped = false

  return {
    mode,
    stop: () => {
      if (stopped) {
        return
      }

      stopped = true
      stopNode()
      source.disconnect()
      sink.disconnect()
    }
  }
}
