import { base64FromBytes } from './live-pcm'

async function jpeg(video: HTMLVideoElement, canvas: HTMLCanvasElement): Promise<string> {
  const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight))
  canvas.width = Math.max(1, Math.round(video.videoWidth * scale))
  canvas.height = Math.max(1, Math.round(video.videoHeight * scale))
  const context = canvas.getContext('2d')

  if (!context) {
    throw new DOMException('Canvas unavailable', 'NotSupportedError')
  }

  context.drawImage(video, 0, 0, canvas.width, canvas.height)
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.75))

  if (blob?.type !== 'image/jpeg') {
    throw new DOMException('JPEG encoding failed', 'EncodingError')
  }

  return base64FromBytes(new Uint8Array(await blob.arrayBuffer()))
}

/** Open the picker during the user gesture. The caller owns cancellation and transport. */
export async function captureScreenFrames(
  signal: AbortSignal,
  onStart: () => void,
  onFrame: (data: string) => void,
  onEnd: () => void
): Promise<void> {
  // Sample locally faster than the send cadence to avoid encoding an old frame on each tick.
  const stream = await navigator.mediaDevices.getDisplayMedia({ audio: false, video: { frameRate: { max: 5 } } })
  const release = () => stream.getTracks().forEach(track => track.stop())

  if (signal.aborted) {
    release()

    return
  }

  signal.addEventListener('abort', release, { once: true })
  const track = stream.getVideoTracks()[0]

  if (track?.readyState !== 'live') {
    onEnd()

    return
  }

  const video = document.createElement('video')
  const canvas = document.createElement('canvas')
  let timer: ReturnType<typeof globalThis.setTimeout> | undefined
  track.addEventListener('ended', onEnd, { signal })
  signal.addEventListener('abort', () => {
    globalThis.clearTimeout(timer)
    video.srcObject = null
    canvas.width = 0
  })
  video.muted = true
  video.srcObject = stream
  onStart()
  await video.play()

  // Schedule only after encoding finishes, never queue a second frame.
  const sample = async (): Promise<void> => {
    if (signal.aborted) {
      return
    }

    try {
      if (!track.muted && video.videoWidth && video.videoHeight) {
        const data = await jpeg(video, canvas)

        if (signal.aborted) {
          return
        }

        if (!track.muted && track.readyState === 'live') {
          onFrame(data)
        }
      }

      timer = globalThis.setTimeout(sample, 1000)
    } catch {
      if (!signal.aborted) {
        onEnd()
      }
    }
  }

  void sample()
}
