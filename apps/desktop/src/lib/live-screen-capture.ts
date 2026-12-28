import { base64FromBytes } from './live-pcm'

/** Size of the cheap thumbnail compared before paying to encode or send the full frame. */
const FINGERPRINT_EDGE = 160

function scaledSize(width: number, height: number, maxEdge: number): [number, number] {
  const scale = Math.min(1, maxEdge / Math.max(width, height))

  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))]
}

function drawScaled(
  video: HTMLVideoElement,
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  readFrequently = false
) {
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d', { willReadFrequently: readFrequently })

  if (!context) {
    throw new DOMException('Canvas unavailable', 'NotSupportedError')
  }

  context.drawImage(video, 0, 0, width, height)

  return context
}

/** Hash a small thumbnail so unchanged screens skip JPEG encoding and model input. */
function frameFingerprint(video: HTMLVideoElement, canvas: HTMLCanvasElement): number {
  const [width, height] = scaledSize(video.videoWidth, video.videoHeight, FINGERPRINT_EDGE)
  const pixels = drawScaled(video, canvas, width, height, true).getImageData(0, 0, width, height).data
  let hash = 2166136261

  for (let index = 0; index < pixels.length; index += 1) {
    hash = Math.imul(hash ^ pixels[index], 16777619)
  }

  return hash >>> 0
}

async function jpeg(video: HTMLVideoElement, canvas: HTMLCanvasElement): Promise<string> {
  const [width, height] = scaledSize(video.videoWidth, video.videoHeight, 1280)
  const context = drawScaled(video, canvas, width, height)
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
  const fingerprintCanvas = document.createElement('canvas')
  let timer: ReturnType<typeof globalThis.setTimeout> | undefined
  let lastFingerprint: null | number = null
  track.addEventListener('ended', onEnd, { signal })
  signal.addEventListener('abort', () => {
    globalThis.clearTimeout(timer)
    video.srcObject = null
    canvas.width = 0
    fingerprintCanvas.width = 0
  })
  video.muted = true
  video.srcObject = stream
  onStart()
  await video.play()

  // Sample once a second. Since this is also the send ceiling, sampling faster
  // would only add CPU work; unchanged screens skip JPEG encoding altogether.
  const sample = async (): Promise<void> => {
    if (signal.aborted) {
      return
    }

    try {
      if (!track.muted && video.videoWidth && video.videoHeight && track.readyState === 'live') {
        const fingerprint = frameFingerprint(video, fingerprintCanvas)

        if (fingerprint === lastFingerprint) {
          timer = globalThis.setTimeout(sample, 1000)

          return
        }

        const data = await jpeg(video, canvas)

        if (signal.aborted) {
          return
        }

        if (!track.muted && track.readyState === 'live') {
          onFrame(data)
          lastFingerprint = fingerprint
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
