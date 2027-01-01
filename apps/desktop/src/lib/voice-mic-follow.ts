import { $voiceInputDevice } from '@/store/voice-prefs'

import { openVoiceMicrophone, resolveVoiceInputDevice } from './voice-input-device'

/**
 * Keeps a running voice call on the microphone it should be using. A capture stays on the device it
 * was opened on, so putting in headphones mid-call left the call listening to the laptop. Every
 * voice engine hands its capture here and swaps in the one it gets back.
 *
 * The microphone `voice.input_device` names is kept for as long as it is there; otherwise the call
 * follows the system default. A capture the OS ended (the device is gone) is replaced too.
 */

/** One device change arrives as several events (added, default moved, its output twin). */
const SETTLE_MS = 300
/** A dead capture with no microphone to replace it is tried again this often. */
const RETRY_MS = 2_000
const QUIET_POLL_MS = 250
/** A switch waits this long at most for the user to stop talking. */
const QUIET_WAIT_MS = 5_000

export interface FollowedMicrophone {
  /** The constraints the capture was opened with. */
  audio: MediaTrackConstraints
  stream: MediaStream
  /** Use `next` from now on, mute included. The old capture is stopped right after. */
  adopt: (next: MediaStream) => void
  /** False while a switch would cut the user's sentence in two. Absent: a switch never does. */
  quiet?: () => boolean
}

const stopCapture = (stream: MediaStream) => stream.getTracks().forEach(track => track.stop())

function captureEnded(stream: MediaStream): boolean {
  const tracks = stream.getAudioTracks()

  return tracks.length > 0 && tracks.every(track => track.readyState === 'ended')
}

/** Which microphone a call should use now, or the one `opened` came from. Null: the browser does not say. */
async function microphoneKey(opened?: MediaStream): Promise<null | string> {
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => [])
  const chosen = resolveVoiceInputDevice(devices, $voiceInputDevice.get())

  // The chosen one is there but would not open: `opened` is the default after all.
  if (chosen && (opened?.getAudioTracks()[0]?.getSettings().deviceId ?? chosen) === chosen) {
    return `chosen ${chosen}`
  }

  const standard = devices.find(device => device.kind === 'audioinput' && device.deviceId === 'default')

  // Its id is always "default"; the device behind it shows in the group and the name.
  return standard ? `default ${standard.groupId} ${standard.label}` : null
}

/** Follow until the returned function is called; a microphone still opening then is closed unused. */
export function followVoiceMicrophone({ adopt, audio, quiet, stream }: FollowedMicrophone): () => void {
  const media = navigator.mediaDevices

  if (!media?.addEventListener || !media.enumerateDevices) {
    return () => undefined
  }

  let current = stream
  let stopped = false
  let running = false
  let again = false
  let timer: ReturnType<typeof setTimeout> | undefined
  let inUse = microphoneKey(stream)

  const schedule = (delay: number) => {
    clearTimeout(timer)
    timer = setTimeout(() => void check(), delay)
  }

  const onDeviceChange = () => schedule(SETTLE_MS)
  const onEnded = () => schedule(0)
  const watchEnd = (watched: MediaStream) =>
    watched.getAudioTracks().forEach(track => track.addEventListener('ended', onEnded))

  const waitForQuiet = async () => {
    for (let waited = 0; waited < QUIET_WAIT_MS && !stopped && !captureEnded(current) && quiet?.() === false; ) {
      await new Promise(resolve => setTimeout(resolve, QUIET_POLL_MS))
      waited += QUIET_POLL_MS
    }
  }

  const follow = async () => {
    const using = await inUse
    const wanted = await microphoneKey()

    if (!captureEnded(current) && (wanted === null || wanted === using)) {
      return
    }

    await waitForQuiet()

    if (stopped) {
      return
    }

    const next = await openVoiceMicrophone(audio).catch(() => null)

    if (!next) {
      if (!stopped && captureEnded(current)) {
        schedule(RETRY_MS)
      }

      return
    }

    const opened = await microphoneKey(next)

    // Hung up meanwhile, or the chosen microphone still does not open and this is the same default again.
    if (stopped || (!captureEnded(current) && opened === using)) {
      stopCapture(next)

      return
    }

    const previous = current
    const enabled = previous.getAudioTracks()[0]?.enabled ?? true
    next.getAudioTracks().forEach(track => (track.enabled = enabled))
    current = next
    inUse = Promise.resolve(opened)
    watchEnd(next)

    try {
      adopt(next)
    } finally {
      stopCapture(previous)
    }
  }

  const check = async () => {
    if (running) {
      again = true

      return
    }

    running = true

    do {
      again = false
      await follow().catch(() => undefined)
    } while (again && !stopped)

    running = false
  }

  media.addEventListener('devicechange', onDeviceChange)
  watchEnd(stream)

  return () => {
    stopped = true
    clearTimeout(timer)
    media.removeEventListener('devicechange', onDeviceChange)
  }
}
