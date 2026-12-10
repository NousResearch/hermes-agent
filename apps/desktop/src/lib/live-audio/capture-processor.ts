// Bundled as a separate worklet asset; these globals belong to AudioWorkletGlobalScope.
// Mic audio is downmixed, band-limited to 16 kHz and cut into 20 ms PCM16 frames here, off the
// main thread, so a busy renderer cannot starve the uplink.
import { Pcm16Framer } from './pcm'
import { downmixToMono, LIVE_CAPTURE_RATE, StreamingDownsampler } from './resampler'

declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort
}
declare const sampleRate: number
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void

class LiveCaptureProcessor extends AudioWorkletProcessor {
  private readonly downsampler = new StreamingDownsampler(sampleRate, LIVE_CAPTURE_RATE)
  private readonly framer = new Pcm16Framer()

  process(inputs: Float32Array[][]): boolean {
    const channels = inputs[0]

    // No connected input this quantum (stream not attached yet); nothing to forward.
    if (channels?.length) {
      const mono = this.downsampler.process(downmixToMono(channels))

      for (const frame of this.framer.push(mono)) {
        this.port.postMessage(frame, [frame])
      }
    }

    // The output stays silent; the microphone is never routed to the speakers.
    return true
  }
}

registerProcessor('hermes-live-capture', LiveCaptureProcessor)

export {}
