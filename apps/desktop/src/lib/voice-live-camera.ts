import { atom } from 'nanostores'

type CameraState = 'off' | 'opening' | 'sharing' | 'error' | 'unavailable'

// https://developers.openai.com/api/docs/guides/voice-webrtc?api=live#share-video
// Reserve only an empty sender. Capture is not part of SDP negotiation.
export function reserveCamera(peer: RTCPeerConnection, enabled = false) {
  if (!enabled) return null
  let tx: RTCRtpTransceiver
  try {
    tx = peer.addTransceiver('video', { direction: 'sendonly' })
  } catch {
    return null
  }
  const state = atom<CameraState>('off')
  let closed = false
  let generation = 0
  let current: MediaStreamTrack | undefined

  function stop(next: CameraState = 'off') {
    generation++
    const track = current
    current = undefined
    if (track) {
      track.onended = null
      track.stop()
      void tx.sender.replaceTrack(null).catch(() => undefined)
    }
    state.set(next)
  }

  async function click(event: Pick<Event, 'type' | 'isTrusted'>) {
    if (closed || !event.isTrusted || event.type !== 'click') return
    if (current || state.get() === 'opening') return stop()
    if (tx.currentDirection !== 'sendonly') return stop('unavailable')
    const id = ++generation
    state.set('opening')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true })
      const tracks = stream.getTracks()
      const [track] = tracks
      if (id !== generation || tracks.length !== 1 || track?.kind !== 'video' || track.readyState !== 'live') {
        tracks.forEach(item => item.stop())
        if (id === generation) stop('error')
        return
      }
      current = track
      track.onended = () => {
        if (id === generation) stop()
      }
      await tx.sender.replaceTrack(track)
      if (id === generation) state.set('sharing')
    } catch {
      if (id === generation) stop('error')
    }
  }

  return {
    publish() {
      if (closed || !$cameraOffers.get()) return
      $callCamera.get()?.close()
      if (tx.currentDirection !== 'sendonly') state.set('unavailable')
      $callCamera.set(this)
    },
    click,
    state,
    close() {
      if ($callCamera.get() === this) $callCamera.set(null)
      closed = true
      stop()
    }
  }
}

// Window-local and deliberately not persisted. Never remember consent to capture.
export const $cameraOffers = atom(false)
export const $callCamera = atom<ReturnType<typeof reserveCamera>>(null)
$cameraOffers.listen(enabled => {
  if (!enabled) $callCamera.get()?.close()
})
