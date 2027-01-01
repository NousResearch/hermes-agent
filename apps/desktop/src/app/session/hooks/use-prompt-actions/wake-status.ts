import type { WakeInputDeviceStatus, WakeStatusResponse } from '@/store/wake-word'

const wakeDeviceLabel = (device?: WakeInputDeviceStatus): string => {
  if (!device) {
    return 'system default'
  }

  const selector = device.selector
  const name = device.name?.trim() || (selector == null ? 'system default' : String(selector))

  return device.hostapi?.trim() ? `${name} (${device.hostapi.trim()})` : name
}

export const renderWakeStatus = (status: WakeStatusResponse): string => {
  const lines = [
    'Wake Word Status',
    `State: ${status.listening ? 'LISTENING' : 'OFF'}`,
    `Phrase: "${status.phrase?.trim() || 'hey hermes'}"`,
    `Provider: ${status.provider?.trim() || 'unknown'}`,
    `Surface: ${status.owner_surface?.trim() || status.configured_surface?.trim() || 'auto'}`,
    `Input: ${wakeDeviceLabel(status.input_device)}`
  ]

  if (status.audio_silent) {
    lines.push('Audio: silent')
  }

  if (status.input_device?.error?.trim()) {
    lines.push(`Input error: ${status.input_device.error.trim()}`)
  }

  if (status.hint?.trim()) {
    lines.push(`Hint: ${status.hint.trim()}`)
  }

  return lines.join('\n')
}
