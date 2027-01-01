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
const DELIVER_MS = 5_000
const QUIET_POLL_MS = 250
/** A switch waits this long at most for the user to stop talking. */
const QUIET_WAIT_MS = 5_000

type TrackProcessor = new (init: { track: MediaStreamTrack }) => { readable: ReadableStream }

export interface FollowedMicrophone {
  /** The constraints the capture was opened with. */
  audio: MediaTrackConstraints
  stream: MediaStream
  /** Use `next` from now on; the old capture is stopped right after. Throws or rejects, with the old
   *  capture still in use, when the call cannot take it. */
  adopt: (next: MediaStream) => Promise<void> | void
  /** False while a switch would cut the user's sentence in two. Absent: a switch never does. */
  quiet?: () => boolean
}

const stopCapture = (stream: MediaStream) => stream.getTracks().forEach(track => track.stop())

function captureEnded(stream: MediaStream): boolean {
  const tracks = stream.getAudioTracks()

  return tracks.length > 0 && tracks.every(track => track.readyState === 'ended')
}

const deviceOf = (stream?: MediaStream) => stream?.getAudioTracks()[0]?.getSettings().deviceId

/** The real devices: the one the user chose, and the one behind the system default. Undefined: the
 *  browser does not say (Linux names neither, and moves a running capture by itself). */
async function findMicrophones() {
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => [])
  const inputs = devices.filter(({ deviceId, kind }) => kind === 'audioinput' && deviceId !== 'communications')
  const entry = inputs.find(({ deviceId }) => deviceId === 'default')
  // The entry's id is always "default"; the device behind it shows in the group and in the name, "Default - "
  // (in the system's language) and then its own. The longest fits best: "Headset Microphone" ends with "Microphone".
  const fits = inputs.filter(
    ({ deviceId, groupId, label }) =>
      deviceId !== 'default' && groupId && label && groupId === entry?.groupId && entry.label.endsWith(label)
  )

  const longest = Math.max(...fits.map(({ label }) => label.length))
  const best = fits.filter(({ label }) => label.length === longest)
  const standard = best.length === 1 ? best[0] : undefined

  return { chosen: resolveVoiceInputDevice(devices, $voiceInputDevice.get()), standard: standard?.deviceId }
}

/** The capture hands over sound (silence counts): a headset can take seconds to wake up. */
async function delivers(stream: MediaStream): Promise<boolean> {
  const Processor = (globalThis as { MediaStreamTrackProcessor?: TrackProcessor }).MediaStreamTrackProcessor

  if (!Processor) {
    return true
  }

  const reader = new Processor({ track: stream.getAudioTracks()[0] }).readable.getReader()
  const timer = setTimeout(() => void reader.cancel(), DELIVER_MS)
  const { done } = await reader.read()
  clearTimeout(timer)
  void reader.cancel()

  return !done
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
  let opening: MediaStream | null = null

  // A chosen microphone that is there but would not open: `stream` is the default after all.
  let inUse = findMicrophones().then(({ chosen, standard }) =>
    chosen && (deviceOf(stream) ?? chosen) === chosen ? chosen : standard
  )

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
    const { chosen, standard } = await findMicrophones()
    const wanted = chosen ?? standard

    // Without the real device's id a second capture could be the open one again: stay.
    if (!captureEnded(current) && (!wanted || wanted === using)) {
      return
    }

    await waitForQuiet()

    if (stopped) {
      return
    }

    // The old capture runs on until the new one delivers: no gap, and nothing lost if it never does.
    const next = await openVoiceMicrophone(audio, standard).catch(() => null)
    opening = next
    // Silent until the call has it: mute can change at any moment before that.
    next?.getAudioTracks().forEach(track => (track.enabled = false))

    const discard = () => {
      next && stopCapture(next)

      if (!stopped && captureEnded(current)) {
        schedule(RETRY_MS)
      }
    }

    if (!next || stopped || !(await delivers(next).catch(() => false))) {
      return discard()
    }

    // Hung up meanwhile, or the chosen microphone still does not open and this is the same default again.
    if (stopped || (!captureEnded(current) && deviceOf(next) === using)) {
      stopCapture(next)

      return
    }

    try {
      await adopt(next)
    } catch {
      return discard()
    }

    const previous = current
    next.getAudioTracks().forEach(track => (track.enabled = previous.getAudioTracks()[0]?.enabled ?? true))
    current = next
    opening = null
    inUse = Promise.resolve(deviceOf(next))
    watchEnd(next)
    stopCapture(previous)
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
  captureEnded(stream) && onEnded()

  return () => {
    stopped = true
    clearTimeout(timer)
    opening && stopCapture(opening)
    media.removeEventListener('devicechange', onDeviceChange)
  }
}
