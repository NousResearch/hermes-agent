// `voice.input_device` picks the microphone the voice capture paths record
// from. The CLI/TUI voice mode honours it as a PortAudio device number or a
// name fragment; the browser (Desktop) lists devices by opaque ID and display
// name, so the hint matches an exact device ID first, then a case-insensitive
// part-of-name match. A value that matches nothing — including the CLI/TUI's
// numeric device indices — resolves to null and the system default input is
// used, and the user is told: capture must not fail over a device preference.

import { translateNow } from '@/i18n'
import { notify } from '@/store/notifications'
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

/** What the device list says about the configured microphone; null when it cannot be read. */
async function configuredDevice(hint: string): Promise<null | { id: null | string; named: boolean }> {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices()

    return {
      id: resolveVoiceInputDevice(devices, hint),
      named: devices.some(device => device.kind === 'audioinput' && device.label !== '')
    }
  } catch {
    return null
  }
}

/** The missing microphone the user was already told about: said once, not on every take. */
let reportedMissing: null | string = null

function reportMissing(hint: string): void {
  if (reportedMissing !== hint) {
    reportedMissing = hint
    notify({
      id: 'voice-input-device',
      kind: 'warning',
      message: translateNow('notifications.voice.chosenMicrophoneMissing', hint)
    })
  }
}

/** The chosen microphone cannot be used: not there, held by another app, or dead. A refused permission
 *  is not one of these, it holds for every microphone. */
const UNUSABLE = ['AbortError', 'NotFoundError', 'NotReadableError', 'OverconstrainedError']
const deviceUnusable = (error: unknown) => error instanceof DOMException && UNUSABLE.includes(error.name)

/**
 * The one way every voice capture (dictation, Voice Chat, the live engines and their uncancelled
 * twin) opens the microphone: the device `voice.input_device` names, else the system default. A
 * named device that is not there or does not open falls back to the default and says so.
 *
 * `standard` is the real device behind the system default, for a call that already captures: asking for
 * "the default" again can hand back the capture that is still open, on the old device.
 */
export async function openVoiceMicrophone(wanted: MediaTrackConstraints, standard?: string): Promise<MediaStream> {
  const audio = standard ? { ...wanted, deviceId: { exact: standard } } : wanted
  const hint = $voiceInputDevice.get()
  const media = navigator.mediaDevices

  if (!hint || !media.enumerateDevices) {
    return media.getUserMedia({ audio })
  }

  let device = await configuredDevice(hint)
  let fallback: MediaStream | null = null

  // Device names are hidden until the page has the microphone permission: ask for it first.
  if (device && !device.id && !device.named) {
    fallback = await media.getUserMedia({ audio })
    device = await configuredDevice(hint)
  }

  if (device?.id) {
    try {
      const chosen = await media.getUserMedia({ audio: { ...audio, deviceId: { exact: device.id } } })
      fallback?.getTracks().forEach(track => track.stop())
      reportedMissing = null

      return chosen
    } catch (error) {
      if (!deviceUnusable(error)) {
        fallback?.getTracks().forEach(track => track.stop())

        throw error
      }
    }
  }

  fallback ??= await media.getUserMedia({ audio })

  if (device) {
    reportMissing(hint)
  }

  return fallback
}
