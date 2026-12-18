import { describe, expect, it } from 'vitest'

import { resolveVoiceInputDevice } from './voice-input-device'

describe('resolveVoiceInputDevice', () => {
  const devices = [
    { kind: 'audioinput', deviceId: 'default', label: 'Default' },
    { kind: 'audioinput', deviceId: '253bc697', label: 'HyperX QuadCast S Analog Stereo' },
    { kind: 'audioinput', deviceId: '080644a3', label: 'UMC1820 Pro' },
    { kind: 'audiooutput', deviceId: 'spk', label: 'Speakers' }
  ]

  it('matches an exact device ID', () => {
    expect(resolveVoiceInputDevice(devices, '253bc697')).toBe('253bc697')
  })

  it('matches a case-insensitive part of the device name', () => {
    expect(resolveVoiceInputDevice(devices, 'quadcast')).toBe('253bc697')
    expect(resolveVoiceInputDevice(devices, 'HYPERX QUADCAST S')).toBe('253bc697')
    expect(resolveVoiceInputDevice(devices, ' umc ')).toBe('080644a3')
  })

  it('prefers an exact device ID over a name-fragment match', () => {
    const tricky = [
      { kind: 'audioinput', deviceId: 'abc', label: 'Something Else' },
      { kind: 'audioinput', deviceId: 'def', label: 'abc' }
    ]

    expect(resolveVoiceInputDevice(tricky, 'abc')).toBe('abc')
  })

  it('returns null for no match, blanks, and non-string hints', () => {
    expect(resolveVoiceInputDevice(devices, 'nope')).toBe(null)
    expect(resolveVoiceInputDevice(devices, '   ')).toBe(null)
    expect(resolveVoiceInputDevice(devices, '')).toBe(null)
    expect(resolveVoiceInputDevice(devices, null)).toBe(null)
    expect(resolveVoiceInputDevice(devices, undefined)).toBe(null)
  })

  it('never resolves to the pseudo "default" device', () => {
    expect(resolveVoiceInputDevice(devices, 'Default')).toBe(null)
    expect(resolveVoiceInputDevice(devices, 'default')).toBe(null)
  })

  it('ignores non-input devices even when their label matches', () => {
    const speakerFirst = [
      { kind: 'audiooutput', deviceId: 'spk', label: 'QuadCast Speakers' },
      ...devices
    ]

    expect(resolveVoiceInputDevice(speakerFirst, 'QuadCast')).toBe('253bc697')
  })
})