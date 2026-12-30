// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $notifications } from '@/store/notifications'
import { $voiceInputDevice } from '@/store/voice-prefs'

import { openVoiceMicrophone, resolveVoiceInputDevice } from './voice-input-device'
import { openUncancelled } from './voice-talk-over'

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

describe('openVoiceMicrophone', () => {
  const plugged = [
    { deviceId: 'default', kind: 'audioinput', label: 'Default' },
    { deviceId: 'usb', kind: 'audioinput', label: 'HyperX QuadCast S' }
  ]

  function browser(devices: () => typeof plugged) {
    const opened: unknown[] = []

    const getUserMedia = vi.fn(async ({ audio }: { audio: MediaTrackConstraints }) => {
      opened.push((audio.deviceId as undefined | { exact: string })?.exact ?? 'default')
      const track = { getSettings: () => ({ echoCancellation: audio.echoCancellation }), stop: vi.fn() }

      return { getAudioTracks: () => [track], getTracks: () => [track] }
    })

    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { enumerateDevices: async () => devices(), getUserMedia }
    })

    return opened
  }

  afterEach(() => {
    $voiceInputDevice.set(null)
    $notifications.set([])
    Reflect.deleteProperty(navigator, 'mediaDevices')
  })

  it('the talk-over twin listens to the chosen microphone too, not to the system default', async () => {
    const opened = browser(() => plugged)
    $voiceInputDevice.set('quadcast')

    await openVoiceMicrophone({ echoCancellation: true })
    await openUncancelled()

    expect(opened).toEqual(['usb', 'usb'])
  })

  it('an unplugged microphone falls back to the default and says so once', async () => {
    const opened = browser(() => plugged.slice(0, 1))
    $voiceInputDevice.set('QuadCast')

    await openVoiceMicrophone({})
    await openVoiceMicrophone({})

    expect(opened).toEqual(['default', 'default'])
    expect($notifications.get().map(({ message }) => message)).toEqual([
      '“QuadCast” is not connected. Using your default microphone.'
    ])
  })

  it.each([
    ['NotReadableError', 'HyperX'],
    ['AbortError', 'QuadCast S']
  ])('a chosen microphone that does not open (%s) falls back too', async (name, hint) => {
    const opened = browser(() => plugged)
    $voiceInputDevice.set(hint)
    const open = navigator.mediaDevices.getUserMedia

    navigator.mediaDevices.getUserMedia = async constraints => {
      const stream = await open(constraints)

      if (opened.at(-1) === 'usb') {
        throw new DOMException('in use', name)
      }

      return stream
    }

    await openVoiceMicrophone({})

    expect(opened).toEqual(['usb', 'default'])
    expect($notifications.get()).toHaveLength(1)
  })

  it('a refused permission fails, whatever microphone is chosen', async () => {
    browser(() => plugged)
    $voiceInputDevice.set('QuadCast')

    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException('denied', 'NotAllowedError')
    }

    await expect(openVoiceMicrophone({})).rejects.toThrow('denied')
    expect($notifications.get()).toEqual([])
  })

  it('device names hidden before the microphone permission do not count as unplugged', async () => {
    let allowed = false
    const opened = browser(() => plugged.map(device => (allowed ? device : { ...device, deviceId: '', label: '' })))
    $voiceInputDevice.set('QuadCast')
    const ask = navigator.mediaDevices.getUserMedia
    navigator.mediaDevices.getUserMedia = async constraints => ((allowed = true), ask(constraints))

    await openVoiceMicrophone({})

    expect(opened).toEqual(['default', 'usb'])
    expect($notifications.get()).toEqual([])
  })
})
