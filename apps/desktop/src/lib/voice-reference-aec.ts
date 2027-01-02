import processorUrl from './voice-reference-aec-processor.ts?worker&url'

/**
 * Takes Hermes' own voice out of what the microphone hears. The browser's echo canceller does not reliably
 * do that for sound this app plays itself (Windows speakers above all), and the reply then interrupts itself.
 *
 * Playback publishes the output its voice goes through, behind the talk-over mute. Every capture listens to
 * those outputs as they play, so a mute, an unmute, a stop and a late start reach the filter by themselves.
 */

interface Voice {
  context: AudioContext
  /** Opened by the first microphone that needs it. */
  stream: MediaStream | null
}

const voices = new Map<AudioNode, Voice>()
const microphones = new Set<() => void>()
/** How much of the speakers each running filter's microphone hears. */
const couplings = new Map<AudioWorkletNode, number>()

/** One capture that hears the speakers settles it for all: they share a room. */
function shareCoupling(filter: AudioWorkletNode, coupling: number): void {
  couplings.set(filter, coupling)
  const room = Math.max(...couplings.values())
  couplings.forEach((_, other) => other.port.postMessage(room))
}

/** `output` carries the voice to the speakers of `context`. It stays known until that context closes. */
export function publishEchoReference(context: AudioContext, output: AudioNode): void {
  for (const [known, voice] of voices) {
    if (voice.context.state === 'closed') {
      voices.delete(known)
    }
  }

  if (!voices.has(output)) {
    voices.set(output, { context, stream: null })
  }

  microphones.forEach(listen => listen())
}

function voiceStream(output: AudioNode, voice: Voice): MediaStream {
  if (!voice.stream) {
    const tap = voice.context.createMediaStreamDestination()
    output.connect(tap)
    voice.stream = tap.stream
  }

  return voice.stream
}

export interface EchoFilter {
  /** Microphones connect here. Another one may take over at any time. */
  readonly input: AudioNode
  /** The microphone without the voice; as it came while no voice has played, or when the filter cannot run. */
  readonly output: AudioNode
  stop: () => void
}

export function openEchoFilter(context: AudioContext): EchoFilter {
  const input = context.createGain()
  const output = context.createGain()
  const heard = new Map<AudioNode, MediaStreamAudioSourceNode>()
  let node: AudioWorkletNode | null = null
  input.connect(output)

  const stop = () => {
    microphones.delete(listen)
    heard.forEach(source => source.disconnect())
    heard.clear()

    if (node) {
      input.disconnect()
      input.connect(output)
      node.onprocessorerror = null
      node.port.onmessage = null
      couplings.delete(node)
      node.port.postMessage('stop')
      node.disconnect()
      node = null
    }
  }

  const start = () => {
    const filter = new AudioWorkletNode(context, 'hermes-voice-reference-aec', {
      channelCount: 1,
      channelCountMode: 'explicit',
      numberOfInputs: 2,
      outputChannelCount: [1]
    })

    filter.onprocessorerror = stop
    filter.port.onmessage = ({ data }: MessageEvent<number>) => shareCoupling(filter, data)
    input.disconnect()
    input.connect(filter)
    filter.connect(output)

    return filter
  }

  const listen = () => {
    try {
      for (const [known, source] of heard) {
        if (!voices.has(known)) {
          source.disconnect()
          heard.delete(known)
        }
      }

      for (const [known, voice] of voices) {
        if (!heard.has(known)) {
          const source = context.createMediaStreamSource(voiceStream(known, voice))
          heard.set(known, source)
          node ??= start()
          source.connect(node, 0, 1)
        }
      }
    } catch {
      // The microphone goes on unfiltered.
      stop()
    }
  }

  let stopped = false
  void (async () => {
    await context.audioWorklet.addModule(processorUrl)

    if (!stopped) {
      microphones.add(listen)
      listen()
    }
  })().catch(stop)

  return {
    input,
    output,
    stop: () => {
      stopped = true
      stop()
    }
  }
}
