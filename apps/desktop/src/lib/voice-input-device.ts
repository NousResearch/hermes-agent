// `voice.input_device` picks the microphone the voice capture paths record
// from. The CLI/TUI voice mode honours it as a PortAudio device number or a
// name fragment; the browser (Desktop) lists devices by opaque ID and display
// name, so the hint matches an exact device ID first, then a case-insensitive
// part-of-name match. A value that matches nothing — including the CLI/TUI's
// numeric device indices — resolves to null and the system default input is
// used: capture must not fail over a device preference.

import { $voiceInputDevice } from '@/store/voice-prefs'

/** The device facts the resolver needs; `MediaDeviceInfo` satisfies it. */
export interface AudioInputDescriptor {
  kind: string
  deviceId: string
  label: string
}

export function resolveVoiceInputDevice(
  devices: readonly AudioInputDescriptor[],
  hint: string | null | undefined
): string | null {
  if (typeof hint !== 'string') {
    return null
  }

  const trimmed = hint.trim()

  if (trimmed === '') {
    return null
  }

  for (const device of devices) {
    if (device.kind === 'audioinput' && device.deviceId !== 'default' && device.deviceId === trimmed) {
      return device.deviceId
    }
  }

  const needle = trimmed.toLowerCase()

  for (const device of devices) {
    if (device.kind !== 'audioinput' || device.deviceId === '' || device.deviceId === 'default') {
      continue
    }

    if (device.label.toLowerCase().includes(needle)) {
      return device.deviceId
    }
  }

  return null
}

/** Apply the configured `voice.input_device` to a capture constraint set. An
 *  unreadable device list or an unmatched hint leaves the system default in
 *  place (warned in the console, never fatal): a device preference must not
 *  be able to break capture. */
export async function withVoiceInputDeviceHint(audio: MediaTrackConstraints): Promise<MediaTrackConstraints> {
  const hint = $voiceInputDevice.get()

  if (!hint || !navigator.mediaDevices?.enumerateDevices) {
    return audio
  }

  try {
    const resolved = resolveVoiceInputDevice(await navigator.mediaDevices.enumerateDevices(), hint)

    if (resolved) {
      return { ...audio, deviceId: { exact: resolved } }
    }

    console.warn('[voice] voice.input_device matches no audio input; using the system default')
  } catch {
    // Enumeration failure must not block capture.
  }

  return audio
}