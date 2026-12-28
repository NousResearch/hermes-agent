import type { StringModel } from './midi-strings'

/** Each oscillator has its own harmonic spectrum, envelope in seconds and stereo position. */
export interface Tone {
  partials: number[]
  attack: number
  decay: number
  sustain: number
  release: number
  ratio?: number
  pan?: number
  bright?: boolean
  vibrato?: number
}

interface Patch {
  tones: Tone[]
  string?: StringModel
  tremolo?: { rate: number; depth: number }
  sweep?: { start: number; peak: number; end: number; rise: number }
  noise?: { frequency: number; gain: number; duration: number }
  fm?: { ratio: number; depth: number; decay: number }
}

const pianoString: Tone = {
  partials: [0.49, 0.055, 0.016],
  attack: 0.005,
  decay: 5.3,
  sustain: 0.003,
  release: 0.76
}
const piano: Patch = {
  tones: [
    { ...pianoString, ratio: 0.99925, pan: -0.28 },
    { ...pianoString, ratio: 1.00064, pan: 0.28 }
  ],
  string: { position: 0.135, stiffness: 0.00019, damping: 0.16, brightness: 1.22 },
  noise: { frequency: 1750, gain: 0.3, duration: 0.052 }
}
const brightPiano: Patch = {
  ...piano,
  string: { position: 0.092, stiffness: 0.00026, damping: 0.12, brightness: 1.52 }
}
const honkyTonk: Patch = {
  ...brightPiano,
  tones: [
    { ...pianoString, ratio: 0.996 },
    { ...pianoString, ratio: 1.005 }
  ]
}
const tine: Tone = { partials: [0.96, 0.055, 0.02], attack: 0.006, decay: 4.9, sustain: 0.008, release: 0.88 }
const electricPiano: Patch = {
  tones: [tine, { ...tine, ratio: 1.002, partials: [0.18, 0.07], pan: 0.32, decay: 2.35 }],
  fm: { ratio: 3.002, depth: 3.9, decay: 1.26 },
  tremolo: { rate: 4.2, depth: 0.115 }
}
const electricReed: Patch = {
  tones: [{ ...tine, partials: [0.95, 0.17, 0.19, 0.04, 0.05] }],
  fm: { ratio: 1.002, depth: 1.6, decay: 0.64 },
  tremolo: { rate: 5.4, depth: 0.18 }
}
const bell: Patch = {
  tones: [
    { ...tine, partials: [0.8], attack: 0.002, release: 1.2 },
    { ...tine, partials: [0.56], ratio: 2.76, decay: 1.35, release: 0.76, bright: true },
    { ...tine, partials: [0.32], ratio: 5.404, decay: 0.52, release: 0.29, bright: true }
  ]
}
const mallet: Patch = {
  tones: [
    { ...tine, partials: [1, 0.09], attack: 0.002, decay: 0.65, sustain: 0.001 },
    { ...tine, partials: [0.49, 0.22], ratio: 4.01, decay: 0.16, bright: true, sustain: 0.001 }
  ],
  noise: { frequency: 1300, gain: 0.23, duration: 0.023 }
}
const organ: Patch = {
  tones: [
    { partials: [0.66, 0.55, 0.29, 0.35, 0, 0.1, 0, 0.075], attack: 0.009, decay: 0.12, sustain: 0.96, release: 0.093 }
  ],
  noise: { frequency: 2300, gain: 0.12, duration: 0.012 }
}
const plucked: Tone = { partials: [0.95, 0.05], attack: 0.002, decay: 2.9, sustain: 0.006, release: 0.32 }
const pluck: Patch = {
  tones: [plucked],
  string: { position: 0.24, stiffness: 0.000036, damping: 0.11, brightness: 1.1 },
  noise: { frequency: 3400, gain: 0.28, duration: 0.057 }
}
const steel: Patch = {
  ...pluck,
  tones: [plucked, { ...plucked, partials: [0.13, 0.055, 0.065], ratio: 1.003, pan: -0.32 }],
  string: { position: 0.105, stiffness: 0.000082, damping: 0.095, brightness: 1.48 }
}
const bass: Patch = {
  tones: [{ partials: [1.12, 0.19, 0.055], attack: 0.007, decay: 2.55, sustain: 0.044, release: 0.28 }],
  string: { position: 0.195, stiffness: 0.00028, damping: 0.29, brightness: 1.17 },
  noise: { frequency: 640, gain: 0.31, duration: 0.082 }
}
const fingerBass: Patch = {
  tones: [{ partials: [1.08, 0.3, 0.12, 0.037], attack: 0.005, decay: 3.4, sustain: 0.105, release: 0.2 }],
  string: { position: 0.268, stiffness: 0.000075, damping: 0.22, brightness: 0.93 },
  noise: { frequency: 1080, gain: 0.13, duration: 0.045 }
}
const synthBass: Patch = {
  sweep: { start: 6, peak: 18, end: 3, rise: 0.011 },
  tones: [{ partials: [0.95, 0.38, 0.19, 0.13, 0.09], attack: 0.006, decay: 0.36, sustain: 0.68, release: 0.16 }],
  fm: { ratio: 1, depth: 1.45, decay: 0.21 }
}
const bow: Tone = {
  partials: [0.52, 0.3, 0.22, 0.16, 0.13, 0.1, 0.095, 0.078, 0.067, 0.05, 0.04, 0.03],
  attack: 0.082,
  decay: 0.65,
  sustain: 0.78,
  release: 0.55,
  vibrato: 6
}
const strings: Patch = {
  sweep: { start: 3, peak: 13, end: 7, rise: 0.215 },
  tones: [
    { ...bow, ratio: 0.997, pan: -0.52 },
    { ...bow, ratio: 1.003, pan: 0.52, attack: 0.118, vibrato: 9 },
    { ...bow, partials: [0.42, 0.21, 0.12], attack: 0.048 }
  ]
}
const brass: Patch = {
  sweep: { start: 2, peak: 10, end: 5, rise: 0.055 },
  tones: [
    { partials: [0.81, 0.43, 0.23], attack: 0.024, decay: 0.48, sustain: 0.77, release: 0.2, vibrato: 4 },
    {
      partials: [0, 0.36, 0.41, 0.38, 0.3, 0.2, 0.12, 0.08],
      attack: 0.058,
      decay: 0.45,
      sustain: 0.32,
      release: 0.12,
      bright: true
    }
  ]
}
const reed: Patch = {
  tones: [
    {
      partials: [0.84, 0.16, 0.48, 0.07, 0.24, 0.03, 0.1],
      attack: 0.019,
      decay: 0.35,
      sustain: 0.78,
      release: 0.16,
      vibrato: 9
    }
  ],
  noise: { frequency: 1800, gain: 0.14, duration: 0.13 }
}
const flute: Patch = {
  tones: [
    { partials: [0.91, 0.24, 0.06, 0.03], attack: 0.042, decay: 0.38, sustain: 0.84, release: 0.22, vibrato: 13 }
  ],
  noise: { frequency: 4100, gain: 0.18, duration: 0.25 }
}
const lead: Patch = {
  tones: [
    {
      partials: [0.8, 0.05, 0.31, 0.03, 0.19, 0, 0.13, 0, 0.09],
      attack: 0.005,
      decay: 0.28,
      sustain: 0.71,
      release: 0.24,
      vibrato: 5
    }
  ],
  fm: { ratio: 2, depth: 0.35, decay: 0.18 }
}
const cloud: Tone = { partials: [0.52, 0.14, 0.08, 0.04], attack: 0.19, decay: 1.3, sustain: 0.79, release: 1.1 }
const pad: Patch = {
  sweep: { start: 1.5, peak: 9, end: 2.7, rise: 0.65 },
  tones: [
    { ...cloud, ratio: 0.996, pan: -0.65, vibrato: 4 },
    { ...cloud, ratio: 1.004, pan: 0.65, attack: 0.24, vibrato: 3 },
    { ...cloud, partials: [0.46, 0.21, 0.04, 0.11], attack: 0.08 }
  ]
}

const families = [
  piano,
  bell,
  organ,
  pluck,
  bass,
  strings,
  strings,
  brass,
  reed,
  flute,
  lead,
  pad,
  pad,
  pluck,
  mallet,
  lead
]
const programs: Record<number, Patch> = {
  1: brightPiano,
  2: brightPiano,
  3: honkyTonk,
  4: electricPiano,
  5: electricReed,
  6: steel,
  7: pluck,
  12: mallet,
  13: mallet,
  15: steel,
  25: steel,
  29: lead,
  30: lead,
  33: fingerBass,
  34: fingerBass,
  35: fingerBass,
  38: synthBass,
  39: synthBass,
  45: pluck,
  46: pluck,
  47: mallet,
  52: pad,
  53: pad,
  54: pad,
  81: brass,
  98: bell,
  112: bell,
  113: bell
}

export function voiceForProgram(program: number): Patch {
  return programs[program] ?? families[program >> 3]!
}
