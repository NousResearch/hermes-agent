/** Decaying upper modes of a struck or plucked string. The live oscillators carry the fundamental. */
export interface StringModel {
  position: number
  stiffness: number
  damping: number
  brightness: number
}

const RATE = 24000

export function stringModes(ctx: BaseAudioContext, model: StringModel, hz: number): AudioBuffer {
  const buffer = ctx.createBuffer(1, RATE * 2, RATE)
  const data = buffer.getChannelData(0)
  const strike = Math.PI * model.position
  const stretch = model.stiffness * (1 + (hz / 780) ** 2)
  const base = Math.min(1.1, 0.62 * (260 / hz) ** 0.42)

  for (let n = 2; n <= 28; n++) {
    const frequency = n * hz * Math.sqrt(1 + stretch * (n * n - 1))
    if (frequency > RATE * 0.42) {
      break
    }

    const strength = Math.sin(strike * n) / (Math.sin(strike) * n ** 1.65)
    const amplitude = strength * Math.exp(-frequency / 6400)
    const life = base / (1 + model.damping * n ** 1.6)
    const radius = Math.exp(-Math.LN2 / (life * RATE))
    const phase = (2 * Math.PI * frequency) / RATE
    const coefficient = 2 * radius * Math.cos(phase)
    const count = Math.min(data.length, Math.ceil(life * RATE * 10))

    // The resonator recurrence needs only two previous values per mode.
    let previous = 0
    let current = amplitude * Math.sin(phase)
    for (let i = 1; i < count; i++) {
      data[i] = data[i]! + current
      const next = coefficient * current - radius * radius * previous
      previous = current
      current = next
    }
  }

  for (let i = 0; i < RATE / 4; i++) {
    const index = data.length - 1 - i
    data[index] = data[index]! * (i / (RATE / 4))
  }
  return buffer
}
