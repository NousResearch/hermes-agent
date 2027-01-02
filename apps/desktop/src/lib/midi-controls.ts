interface Point {
  sec: number
  value: number
}

export interface MidiControls {
  bend: Point[]
  gain: Point[]
  pan: Point[]
}

interface Event {
  tick: number
  channel: number
  kind: 'bend' | (typeof controlNames)[keyof typeof controlNames]
  value: number
}

const MAX_CONTROLS = 32_768
const controlNames = {
  6: 'dataMsb', 7: 'volume', 10: 'pan', 11: 'expression', 38: 'dataLsb',
  98: 'nrpn', 99: 'nrpn', 100: 'rpnLsb', 101: 'rpnMsb', 121: 'reset'
} as const
const controllers: Partial<Record<number, Event['kind']>> = controlNames

// Match the smoothing interval so dense controller streams cannot flood the audio graph.
const SMOOTHING = 0.005

function addPoint(points: Point[], sec: number, value: number) {
  const last = points.at(-1)
  if (last && sec - last.sec < SMOOTHING) {
    last.value = value
  } else {
    points.push({ sec, value })
  }
}

class ChannelState {
  readonly controls: MidiControls = { bend: [], gain: [], pan: [] }
  private volume = 127
  private expression = 127
  private wheel = 8192
  private rpnMsb = 127
  private rpnLsb = 127
  private semitones = 2
  private cents = 0

  apply(kind: Event['kind'], value: number, sec: number) {
    const { bend, gain, pan } = this.controls
    if (kind === 'reset') {
      // Reset All Controllers leaves the channel mix and registered parameter values alone.
      this.expression = this.rpnMsb = this.rpnLsb = 127
      this.wheel = 8192
      addPoint(bend, sec, 0)
      addPoint(gain, sec, this.volume / 127)
    } else if (kind === 'volume' || kind === 'expression') {
      this[kind] = value
      addPoint(gain, sec, (this.volume * this.expression) / (127 * 127))
    } else if (kind === 'pan') {
      addPoint(pan, sec, (value - 64) / (value < 64 ? 64 : 63))
    } else if (kind === 'rpnMsb' || kind === 'rpnLsb') {
      this[kind] = value
    } else if (kind === 'nrpn') {
      this.rpnMsb = this.rpnLsb = 127
    } else {
      if (kind === 'bend') {
        this.wheel = value
      } else if (this.rpnMsb !== 0 || this.rpnLsb !== 0) {
        return
      } else if (kind === 'dataMsb') {
        this.semitones = value
      } else {
        this.cents = value
      }
      addPoint(bend, sec, ((this.wheel - 8192) * (this.semitones * 100 + this.cents)) / 8192)
    }
  }
}

/** Merge simultaneous tracks before resolving the controller curves for each MIDI channel. */
export class PerformanceMap {
  private readonly patterns = new Map<number, Event[]>()
  private count = 0
  private finalCount = 0
  private readonly finalEvents = new Map<number, Map<string, Event>>()

  constructor(private readonly warnings: string[]) {}

  record(pattern: number, tick: number, channel: number, message: number, a: number, b: number) {
    const kind = message === 0xe0 ? 'bend' : controllers[a]
    if (!kind) {
      return
    }
    const event = { tick, channel, kind, value: kind === 'bend' ? a + (b << 7) : b }
    if (++this.count > MAX_CONTROLS) {
      if (this.count === MAX_CONTROLS + 1) {
        this.warnings.push('MIDI controller limit reached')
      }
      // Preserve the last state per controller even when intermediate points must be omitted.
      const final = this.finalEvents.get(pattern) ?? new Map<string, Event>()
      const key = `${channel}:${kind}`
      if (!final.has(key)) {
        if (this.finalCount >= MAX_CONTROLS) {
          return
        }
        this.finalCount++
      }
      if ((final.get(key)?.tick ?? -1) <= tick) {
        final.set(key, event)
      }
      this.finalEvents.set(pattern, final)
      return
    }
    const events = this.patterns.get(pattern) ?? []
    events.push(event)
    this.patterns.set(pattern, events)
  }

  resolve(pattern: number, tickToSec: (tick: number) => number, offset: number) {
    const lanes = new Map<number, MidiControls>()
    const states = new Map<number, ChannelState>()
    const events = this.patterns.get(pattern) ?? []

    const final = this.finalEvents.get(pattern)
    if (final) {
      events.push(...final.values())
    }

    for (const { tick, channel, kind, value } of events.sort((a, b) => a.tick - b.tick)) {
      let state = states.get(channel)
      if (!state) {
        state = new ChannelState()
        states.set(channel, state)
        lanes.set(channel, state.controls)
      }
      state.apply(kind, value, offset + tickToSec(tick))
    }
    return lanes
  }
}

interface Automation {
  track: number
  param: AudioParam
  points: Point[]
  index: number
  offset: number
  end: number
}

function nextPoint(points: Point[], position: number) {
  let lo = 0
  let hi = points.length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (points[mid]!.sec <= position) {
      lo = mid + 1
    } else {
      hi = mid
    }
  }
  return lo
}

/** Schedule only the part of each controller curve inside the audio lookahead. */
export class MidiAutomation {
  private readonly pending = new Set<Automation>()

  add(track: number, param: AudioParam, points: Point[], position: number, when: number, end: number) {
    const index = nextPoint(points, position)
    if (index > 0) {
      param.setValueAtTime(points[index - 1]!.value, when)
    }
    if (index < points.length) {
      this.pending.add({ track, param, points, index, offset: when - position, end })
    }
  }

  advance(now: number, horizon: number) {
    for (const curve of this.pending) {
      const { points, param, offset, end } = curve
      if (end <= now) {
        this.pending.delete(curve)
        continue
      }
      if (points[curve.index]!.sec + offset < now) {
        curve.index = nextPoint(points, now - offset)
        param.setValueAtTime(points[curve.index - 1]!.value, now)
      }
      while (curve.index < points.length) {
        const point = points[curve.index]!
        const time = point.sec + offset
        if (time >= end || time > horizon) {
          break
        }
        param.setTargetAtTime(point.value, time, SMOOTHING)
        curve.index += 1
      }
      if (curve.index === points.length || points[curve.index]!.sec + offset >= end) {
        this.pending.delete(curve)
      }
    }
  }

  clear(track?: number) {
    for (const curve of this.pending) {
      if (track === undefined || curve.track === track) {
        this.pending.delete(curve)
      }
    }
  }
}
