import { describe, expect, it } from 'vitest'

import { stringModes } from './midi-strings'
import { voiceForProgram } from './midi-voices'

function power(data: Float32Array, rate: number, frequency: number, start: number) {
  let sin = 0
  let cos = 0
  for (let i = 0; i < rate / 10; i++) {
    const phase = (i * 2 * Math.PI * frequency) / rate
    const value = data[Math.round(start * rate) + i]!
    sin += value * Math.sin(phase)
    cos += value * Math.cos(phase)
  }
  return sin * sin + cos * cos
}

describe('string resonances', () => {
  it.each([0, 24, 32])('rings above A3 and loses brightness as it decays for program %i', program => {
    const ctx = {
      createBuffer: (_channels: number, length: number, sampleRate: number) => {
        const data = new Float32Array(length)
        return { getChannelData: () => data, sampleRate }
      }
    }
    const buffer = stringModes(ctx as unknown as BaseAudioContext, voiceForProgram(program).string!, 220)
    const data = buffer.getChannelData(0)
    const energy = (hz: number, start: number) => power(data, buffer.sampleRate, hz, start)
    expect(data.every(Number.isFinite)).toBe(true)
    expect(energy(440, 0)).toBeGreaterThan(100 * energy(220, 0))
    expect(energy(440, 0.5)).toBeLessThan(energy(440, 0))
    expect(energy(880, 0.5) / energy(440, 0.5)).toBeLessThan(energy(880, 0) / energy(440, 0))
    expect(data.at(-1)).toBeCloseTo(0, 6)
  })
})
