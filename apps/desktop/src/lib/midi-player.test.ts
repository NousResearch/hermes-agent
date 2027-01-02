// @vitest-environment jsdom
import { act, fireEvent, render, screen } from '@testing-library/react'
import { createElement, StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PreviewMidi } from '@/app/chat/right-rail/preview-midi'
import { MidiPlayback } from '@/components/chat/midi-playback'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import { type ParsedMidiFile, parseMidiBytes } from './midi-parser'
import { MidiWebAudioPlayer } from './midi-player'

interface MockParam {
  exponentialRampToValueAtTime: ReturnType<typeof vi.fn>
  linearRampToValueAtTime: ReturnType<typeof vi.fn>
  setTargetAtTime: ReturnType<typeof vi.fn>
  setValueAtTime: ReturnType<typeof vi.fn>
  value: number
}

function makeParam(initial = 0): MockParam {
  return {
    exponentialRampToValueAtTime: vi.fn(),
    linearRampToValueAtTime: vi.fn(),
    setTargetAtTime: vi.fn(),
    setValueAtTime: vi.fn(),
    value: initial
  }
}

class FakeAudioContext {
  currentTime = 0
  destination = {}
  sampleRate = 44100
  state: 'closed' | 'running' | 'suspended' = 'running'

  oscillators: Array<{
    connect: ReturnType<typeof vi.fn>
    frequency: MockParam
    detune: MockParam
    setPeriodicWave: ReturnType<typeof vi.fn>
    onended: (() => void) | null
    start: ReturnType<typeof vi.fn>
    stop: ReturnType<typeof vi.fn>
    type: string
  }> = []

  bufferSources: Array<{
    buffer: unknown
    connect: ReturnType<typeof vi.fn>
    onended: (() => void) | null
    start: ReturnType<typeof vi.fn>
    stop: ReturnType<typeof vi.fn>
  }> = []

  gains: Array<{ connect: ReturnType<typeof vi.fn>; gain: MockParam }> = []

  resumeImpl: () => Promise<void> = async () => {
    this.state = 'running'
  }

  close = vi.fn(async () => {
    this.state = 'closed'
  })

  resume = vi.fn(() => this.resumeImpl())

  createDynamicsCompressor() {
    return {
      attack: makeParam(),
      connect: vi.fn(),
      knee: makeParam(),
      ratio: makeParam(),
      release: makeParam(),
      threshold: makeParam()
    }
  }

  createGain() {
    const node = { connect: vi.fn(), disconnect: vi.fn(), gain: makeParam(1) }
    this.gains.push(node)
    return node
  }

  createConvolver() {
    return { connect: vi.fn(), disconnect: vi.fn(), buffer: null, normalize: true }
  }

  createBiquadFilter() {
    return { connect: vi.fn(), frequency: makeParam(1000), type: 'lowpass' }
  }

  createPeriodicWave = vi.fn((_real: Float32Array, imag: Float32Array) => ({ imag }))

  createStereoPanner() {
    return { connect: vi.fn(), pan: makeParam() }
  }

  createOscillator() {
    const osc = {
      connect: vi.fn(),
      frequency: makeParam(440),
      detune: makeParam(),
      setPeriodicWave: vi.fn(),
      onended: null as (() => void) | null,
      start: vi.fn(),
      stop: vi.fn(),
      type: 'sine'
    }
    this.oscillators.push(osc)
    return osc
  }

  createBuffer(_channels: number, length: number) {
    const data = new Float32Array(length)
    return { getChannelData: () => data }
  }

  createBufferSource() {
    const src = {
      buffer: null as unknown,
      playbackRate: makeParam(1),
      detune: makeParam(),
      connect: vi.fn(),
      onended: null as (() => void) | null,
      start: vi.fn(),
      stop: vi.fn()
    }
    this.bufferSources.push(src)
    return src
  }
}

function makeParsedMidi(notes: ParsedMidiFile['notes'], durationSec = 2.0): ParsedMidiFile {
  return {
    barLines: [],
    durationSec,
    format: 1,
    maxPitch: 72,
    maxTick: 960,
    minPitch: 36,
    notes,
    ppqn: 480,
    smpteFps: null,
    smpteTpf: null,
    tempos: [{ bpm: 120, sec: 0, tick: 0, usPerQuarter: 500_000 }],
    timingAt: () => ({ bpm: 120, key: null, meter: { denominator: 4, numerator: 4 } }),
    totalNotes: notes.length,
    tracks: [
      { channels: [0], index: 0, instrument: 'Piano', maxPitch: 72, minPitch: 60, name: 'Keys', noteCount: 1 },
      { channels: [9], index: 1, instrument: 'Drums (Ch 10)', maxPitch: 60, minPitch: 36, name: 'Drums', noteCount: 1 }
    ],
    warnings: []
  }
}

describe('MidiWebAudioPlayer', () => {
  const originalAudioContext = window.AudioContext
  let lastCtx: FakeAudioContext | null = null

  beforeEach(() => {
    vi.useFakeTimers()
    lastCtx = null
    ;(window as unknown as { AudioContext: unknown }).AudioContext = class extends FakeAudioContext {
      constructor() {
        super()
        lastCtx = this
      }
    }
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
    ;(window as unknown as { AudioContext: unknown }).AudioContext = originalAudioContext
  })

  const noteBytes = new Uint8Array([
    77, 84, 104, 100, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0,
    77, 84, 114, 107, 0, 0, 0, 13,
    0, 0x90, 60, 100, 0x83, 0x60, 0x80, 60, 0, 0, 0xff, 0x2f, 0
  ])

  it('plays a partial score in chat with a warning and releases audio when hidden', async () => {
    vi.useRealTimers()
    const damaged = noteBytes.slice(0, -4)
    const readFileDataUrl = vi.fn(async () => 'data:audio/midi;base64,' + btoa(String.fromCharCode(...damaged)))
    vi.stubGlobal('hermesDesktop', { readFileDataUrl })
    const score = (value: boolean) => createElement(PaneVisibleContext.Provider, { value },
      createElement(MidiPlayback, { path: '/work/song.mid' }))
    const view = render(score(true))
    fireEvent.click(screen.getByLabelText('Play MIDI'))
    fireEvent.click(await screen.findByLabelText('Pause MIDI'))
    expect(screen.getByRole('status').textContent).toContain('incomplete')
    const ctx = lastCtx!
    expect(ctx.oscillators[0]!.stop).toHaveBeenCalledWith()
    const count = ctx.oscillators.length
    fireEvent.click(screen.getByLabelText('Play MIDI'))
    await screen.findByLabelText('Pause MIDI')
    expect(ctx.oscillators.length).toBeGreaterThan(count)
    expect(readFileDataUrl).toHaveBeenCalledTimes(1)
    expect(readFileDataUrl).toHaveBeenCalledWith('/work/song.mid', { maxBytes: 16 * 1024 * 1024 })
    view.rerender(score(false))
    expect(ctx.close).toHaveBeenCalledOnce()
  })

  it('cuts every source at All Sound Off and leaves later notes playable on seek', async () => {
    const track = [
      0, 0x90, 60, 100, 0, 0xb0, 64, 127, 60, 0x80, 60, 0,
      60, 0xb0, 120, 0, 0, 0x90, 64, 100, 0x83, 0x60, 0xff, 47, 0
    ]
    const midi = parseMidiBytes(new Uint8Array([...noteBytes.slice(0, 21), track.length, ...track]))
    const player = new MidiWebAudioPlayer(midi)
    await player.play()
    const ctx = lastCtx!
    for (const source of [ctx.oscillators[0]!, ctx.bufferSources[0]!]) {
      expect(source.stop.mock.calls[0]![0]).toBeCloseTo(0.125, 2)
    }
    const count = ctx.oscillators.length
    player.seek(0.3)
    const resumed = ctx.oscillators.slice(count)
    expect(resumed).toHaveLength(2)
    expect(resumed[0]!.frequency.setValueAtTime.mock.calls[0]![0]).toBeGreaterThan(320)
    player.dispose()
  })

  it('plays a note after Strict Mode replays the preview effects and closes on unmount', async () => {
    const view = render(createElement(StrictMode, null, createElement(PreviewMidi, { bytes: noteBytes, label: 'note.mid' })))

    await act(async () => {
      fireEvent.click(screen.getByLabelText('Play MIDI'))
    })

    expect(lastCtx?.oscillators[0]?.start).toHaveBeenCalledOnce()
    expect(screen.getByLabelText('Pause MIDI')).toBeTruthy()
    view.unmount()
    expect(lastCtx?.close).toHaveBeenCalledOnce()
  })

  it.each(['resume', 'seek'])('restores only the remaining sustained melody on %s', async action => {
    const held = { channel: 0, program: 0, endSec: 4, endTick: 3840, pitch: 60, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      held,
      { ...held, pitch: 64, endSec: 1, endTick: 960 },
      { ...held, channel: 9, pitch: 42, track: 1 }
    ], 4))

    await player.play()
    const ctx = lastCtx!
    const attacks = ctx.bufferSources.length
    const initial = ctx.oscillators.length
    ctx.currentTime = 2

    if (action === 'resume') {
      player.pause()
      await player.play()
    } else {
      player.seek(2)
    }

    expect(ctx.bufferSources).toHaveLength(attacks)
    const resumed = ctx.oscillators.slice(initial)
    expect(resumed.length).toBeGreaterThan(0)
    for (const voice of resumed) {
      expect(voice.start).toHaveBeenCalledOnce()
      const frequency = voice.frequency.setValueAtTime.mock.calls[0]![0]
      expect(frequency).toBeGreaterThan(260)
      expect(frequency).toBeLessThan(264)
      const stopAt = voice.stop.mock.calls[0]![0]
      expect(stopAt).toBeGreaterThanOrEqual(4)
      expect(stopAt).toBeLessThan(5)
    }
    player.dispose()
  })

  it('reveals a held note when its initially muted track is unmuted', async () => {
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      { channel: 0, program: 0, endSec: 4, endTick: 3840, pitch: 60, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    ], 4))
    player.setTrackFilters(new Set([0]), null)
    await player.play()
    const ctx = lastCtx!
    const track = ctx.gains.find(node => node.gain.value === 0 && node.gain.setValueAtTime.mock.calls.length === 0)
    expect(track).toBeDefined()
    ctx.currentTime = 1
    player.setTrackFilters(new Set(), null)
    expect(track?.gain.setTargetAtTime).toHaveBeenCalledWith(1, 1, expect.any(Number))
    expect(ctx.oscillators[0]?.start).toHaveBeenCalledOnce()
    player.dispose()
  })

  it.each(['before', 'during'])('keeps the melody audible when soloing %s a dense chord', async timing => {
    const note = { channel: 0, program: 4, endSec: 1, endTick: 960, pitch: 60, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    const chord = Array.from({ length: 51 }, (_, i) => ({ ...note, pitch: 30 + i }))
    const player = new MidiWebAudioPlayer(makeParsedMidi([...chord, { ...note, track: 1, pitch: 81, program: 16 }]))
    if (timing === 'before') {
      player.setTrackFilters(new Set(), 1)
    }
    await player.play()
    if (timing === 'during') {
      lastCtx!.currentTime = 0.4
      player.setTrackFilters(new Set(), 1)
    }
    expect(lastCtx!.oscillators.some(osc => osc.frequency.setValueAtTime.mock.calls[0]?.[0] === 880)).toBe(true)
    player.dispose()
  })

  it('skips expired keys and drums and ages a held note after a late callback', async () => {
    const note = { channel: 0, program: 16, endSec: 0.3, endTick: 288, pitch: 60, startSec: 0.2, startTick: 192, track: 0, velocity: 100 }
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      note,
      { ...note, channel: 9, pitch: 42, endSec: 1 },
      { ...note, pitch: 69, endSec: 1 }
    ]))
    await player.play()
    const ctx = lastCtx!
    ctx.currentTime = 0.6
    vi.advanceTimersByTime(30)
    expect(ctx.bufferSources).toHaveLength(0)
    expect(ctx.oscillators).toHaveLength(1)
    expect(ctx.oscillators[0]!.frequency.setValueAtTime.mock.calls[0]![0]).toBe(440)
    expect(ctx.oscillators[0]!.stop.mock.calls[0]![0]).toBeLessThan(1.12)
    player.dispose()
  })

  function suspendAudio() {
    const resolvers: Array<() => void> = []
    vi.stubGlobal('AudioContext', class extends FakeAudioContext {
      constructor() {
        super()
        lastCtx = this
        this.state = 'suspended'
        this.resumeImpl = () => new Promise<void>(resolve => resolvers.push(() => {
          this.state = 'running'
          resolve()
        }))
      }
    })
    return () => resolvers.forEach(resolve => resolve())
  }

  it('ignores a superseded resume when a second Play succeeds', async () => {
    const resume = suspendAudio()
    const view = render(createElement(PreviewMidi, { bytes: noteBytes, label: 'note.mid' }))
    fireEvent.click(screen.getByLabelText('Play MIDI'))
    fireEvent.click(screen.getByLabelText('Play MIDI'))
    await act(async () => resume())
    expect(screen.getByLabelText('Pause MIDI')).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
    view.unmount()
  })

  it('returns false when AudioContext is unavailable', async () => {
    ;(window as unknown as { AudioContext: unknown }).AudioContext = undefined
    const player = new MidiWebAudioPlayer(makeParsedMidi([]))
    expect(await player.play()).toBe(false)
    expect(player.isPlaying).toBe(false)
  })

  it('cancels both pending starts when disposed during resume', async () => {
    const resume = suspendAudio()
    const player = new MidiWebAudioPlayer(makeParsedMidi([]))
    const p1 = player.play()
    const p2 = player.play()
    player.dispose()
    resume()

    expect(await p1).toBe(false)
    expect(await p2).toBe(false)
    expect(player.isPlaying).toBe(false)
    expect(lastCtx?.close).toHaveBeenCalledTimes(1)
  })

  it('ramps per-track GainNode live when muting or soloing mid-playback', async () => {
    const midi = makeParsedMidi([
      { channel: 0, program: 0, endSec: 4.0, endTick: 3840, pitch: 44, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    ], 4.0)
    const player = new MidiWebAudioPlayer(midi)

    expect(await player.play()).toBe(true)
    expect(player.isPlaying).toBe(true)

    player.setTrackFilters(new Set([0]), null)
    const trackGain = lastCtx!.gains.find(node => node.gain.setTargetAtTime.mock.calls.at(-1)?.[0] === 0)!
    expect(trackGain.gain.setTargetAtTime).toHaveBeenCalledWith(0, 0, 0.012)

    player.setTrackFilters(new Set(), 0)
    expect(trackGain.gain.setTargetAtTime).toHaveBeenCalledWith(1, 0, 0.012)

    player.dispose()
  })

  it('seeks into the sostenuto latch without reviving a later attack', async () => {
    const track = [
      0, 0x90, 60, 100, 60, 0xb0, 66, 127, 60, 0x90, 72, 100,
      60, 0x80, 60, 0, 0, 72, 0, 0x86, 0x0c, 0xb0, 66, 0, 0x83, 0x60, 0xff, 47, 0
    ]
    const midi = parseMidiBytes(new Uint8Array([...noteBytes.slice(0, 21), track.length, ...track]))
    const player = new MidiWebAudioPlayer(midi)
    player.seek(0.5)
    await player.play()
    const ctx = lastCtx!
    expect(ctx.oscillators).toHaveLength(2)
    expect(ctx.oscillators[0]!.frequency.setValueAtTime.mock.calls[0]![0]).toBeCloseTo(262, -1)
    player.seek(1.1)
    expect(ctx.oscillators).toHaveLength(2)
    player.dispose()
  })

  it('restores a pedal-held voice without re-striking after the key is up', async () => {
    const note = { channel: 0, program: 0, endSec: 0.25, sustainEndSec: 1.5, endTick: 240, pitch: 60, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    const player = new MidiWebAudioPlayer(makeParsedMidi([note]))
    player.seek(1)
    await player.play()
    const ctx = lastCtx!
    expect(ctx.oscillators[0]?.start).toHaveBeenCalledOnce()
    expect(ctx.bufferSources.length).toBeGreaterThan(0)
    for (const source of ctx.bufferSources) {
      expect(source.start).toHaveBeenCalledWith(expect.any(Number), 1)
    }
    const voices = ctx.oscillators.length
    player.seek(1.6)
    expect(ctx.oscillators).toHaveLength(voices)
    player.dispose()
  })

  it('changes timbre at a fixed pitch and reuses the piano waveform across octaves', async () => {
    const note = { channel: 0, program: 0, endSec: 0.4, endTick: 384, pitch: 60, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      note,
      { ...note, program: 32, startSec: 0.5, endSec: 0.9 },
      { ...note, pitch: 72, startSec: 1, endSec: 1.4 }
    ]))
    await player.play()
    const ctx = lastCtx!
    const firstPiano = ctx.oscillators[0]!.setPeriodicWave.mock.calls[0]![0]
    const bassStart = ctx.oscillators.length
    player.seek(0.5)
    const bass = ctx.oscillators[bassStart]!.setPeriodicWave.mock.calls[0]![0]
    expect(bass.imag).not.toEqual(firstPiano.imag)
    const upperStart = ctx.oscillators.length
    const cached = ctx.createPeriodicWave.mock.calls.length
    player.seek(1)
    expect(ctx.oscillators[upperStart]!.setPeriodicWave.mock.calls[0]![0]).toBe(firstPiano)
    expect(ctx.createPeriodicWave).toHaveBeenCalledTimes(cached)
    player.dispose()
  })

  it('connects a decaying FM modulator to the electric piano carrier', async () => {
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      { channel: 0, program: 4, endSec: 1, endTick: 960, pitch: 69, startSec: 0, startTick: 0, track: 0, velocity: 100 }
    ]))
    await player.play()
    const ctx = lastCtx!
    const carrier = ctx.oscillators.find(osc => osc.setPeriodicWave.mock.calls.length)!
    const modulation = ctx.gains.find(g => g.connect.mock.calls.some(([target]) => target === carrier.frequency))
    expect(modulation).toBeDefined()
    const initial = modulation!.gain.setValueAtTime.mock.calls[0]![0]
    expect(initial).toBeGreaterThan(0)
    expect(modulation!.gain.exponentialRampToValueAtTime.mock.calls[0]![0]).toBeLessThan(initial)
    player.dispose()
  })

  it('restores an active bend on seek and schedules the return to pitch at the right time', async () => {
    const controls = { gain: [], pan: [], bend: [{ sec: 0.5, value: 170 }, { sec: 2.5, value: 0 }] }
    const player = new MidiWebAudioPlayer(makeParsedMidi([
      { channel: 0, program: 16, endSec: 4, endTick: 3840, pitch: 69, startSec: 0, startTick: 0, track: 0, velocity: 100, controls }
    ], 4))
    player.seek(2)
    await player.play()

    const voice = lastCtx!.oscillators[0]!
    const start = voice.start.mock.calls[0]![0]
    expect(voice.detune.setValueAtTime).toHaveBeenCalledWith(170, start)
    expect(voice.detune.setTargetAtTime).not.toHaveBeenCalled()
    lastCtx!.currentTime = 0.45
    vi.advanceTimersByTime(60)
    expect(voice.detune.setTargetAtTime).toHaveBeenCalledOnce()
    const [cents, time] = voice.detune.setTargetAtTime.mock.calls[0]!
    expect(cents).toBe(0)
    expect(time).toBeCloseTo(start + 0.5, 6)
    player.dispose()
  })

  it('routes GM percussion accurately (cymbals use noise, High Tom 50 & Cowbell 56 use pitched oscillator)', async () => {
    const midi = makeParsedMidi([
      { channel: 9, program: 0, endSec: 0.1, endTick: 120, pitch: 42, startSec: 0, startTick: 0, track: 1, velocity: 100 }, // Closed Hat -> noise
      { channel: 9, program: 0, endSec: 0.1, endTick: 120, pitch: 50, startSec: 0.01, startTick: 10, track: 1, velocity: 100 }, // High Tom -> osc
      { channel: 9, program: 0, endSec: 0.1, endTick: 120, pitch: 56, startSec: 0.02, startTick: 20, track: 1, velocity: 100 } // Cowbell -> osc
    ], 1.0)
    const player = new MidiWebAudioPlayer(midi)
    expect(await player.play()).toBe(true)
    expect(lastCtx!.bufferSources).toHaveLength(1)
    expect(lastCtx!.oscillators).toHaveLength(3)
    player.dispose()
  })

  it('fires onEnded once playback passes duration', async () => {
    const onEnded = vi.fn()
    const midi = makeParsedMidi([], 0.2)
    const player = new MidiWebAudioPlayer(midi, { onEnded })
    expect(await player.play()).toBe(true)

    lastCtx!.currentTime = 0.5
    vi.advanceTimersByTime(60)
    expect(onEnded).toHaveBeenCalledTimes(1)
    expect(player.isPlaying).toBe(false)
    player.dispose()
  })
})
