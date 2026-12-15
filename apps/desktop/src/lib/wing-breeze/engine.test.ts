import { describe, expect, it } from 'vitest'

import { createWingBreeze, type DeepPartial, parseColorRGB, type RGBAImage, type WingBreezeSettings } from './engine'

const SIZE = { width: 320, height: 180 }

/** A hard-edged "wing" block with a soft edge, drawn straight into an RGBA buffer (no decoder). */
function sourceImage(): RGBAImage {
  const width = 64, height = 32
  const data = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const inside = x >= 6 && x <= 56 && y >= 6 && y <= 24
      const p = (y * width + x) * 4
      data[p] = data[p + 1] = data[p + 2] = 255
      data[p + 3] = inside ? 255 : 0
    }
  }
  return { width, height, data }
}

const settings: DeepPartial<WingBreezeSettings> = {
  ...SIZE,
  background: null,
  ink: '#0000f2',
  wing: { widthPct: 42, dotSize: 1, offsetXPct: 3, offsetYPct: 4 },
}

describe('wing-breeze engine', () => {
  it('renders the same pixels for the same time and settings', () => {
    const engine = createWingBreeze(sourceImage(), settings)
    const a = Uint32Array.from(engine.render(1.234, new Uint32Array(SIZE.width * SIZE.height)))
    const b = Uint32Array.from(engine.render(1.234, new Uint32Array(SIZE.width * SIZE.height)))

    expect(a.length).toBe(SIZE.width * SIZE.height)
    expect(Array.from(a)).toEqual(Array.from(b))
    expect(a.some(pixel => pixel !== 0)).toBe(true)
  })

  it('is a seamless loop: render(0) equals render(duration)', () => {
    const engine = createWingBreeze(sourceImage(), settings)

    expect(Array.from(engine.render(0))).toEqual(Array.from(engine.render(engine.duration)))
  })

  it('preserves soft edges when each source pixel is replicated at a higher resolution', () => {
    const { width, height, data } = sourceImage()
    const larger = new Uint8ClampedArray(data.length * 9)
    for (let i = 0; i < width * height; i++) {
      const x = i % width
      const y = Math.floor(i / width)
      if (data[4 * i + 3]) {
        data[4 * i + 3] = 10 + ((i * 17) % 246)
      }
      const pixel = data.subarray(4 * i, 4 * i + 4)
      for (let dy = 0; dy < 3; dy++) {
        for (let dx = 0; dx < 3; dx++) {
          larger.set(pixel, 4 * ((3 * y + dy) * 3 * width + 3 * x + dx))
        }
      }
    }

    const options = { ...settings, width: 97, height: 75 }
    const original = createWingBreeze({ width, height, data }, options)
    const scaled = createWingBreeze({ width: width * 3, height: height * 3, data: larger }, options)
    const frame = original.render(0.4)
    expect(frame.some(pixel => pixel !== 0)).toBe(true)
    expect(scaled.render(0.4)).toEqual(frame)
  })

  it('renders a seek after resizing and relighting just like a fresh engine', () => {
    const engine = createWingBreeze(sourceImage(), settings)
    engine.render(1.2)
    const resize = { width: 257, height: 143 }
    engine.update(resize)
    engine.render(0.8)
    const pose = { flap: { twistDeg: 37, lighting: 0.9 }, dissolve: { strengthPct: 65 } }
    engine.update(pose)
    const fresh = createWingBreeze(sourceImage(), { ...settings, ...resize, ...pose })

    expect(engine.render(0.2)).toEqual(fresh.render(0.2))
    expect(engine.info()).toEqual(fresh.info())
  })

  it('keeps non-wing pixels transparent when background is null', () => {
    const engine = createWingBreeze(sourceImage(), settings)
    const frame = engine.render(0.4, new Uint32Array(SIZE.width * SIZE.height))

    // The top-left corner is outside the wing box: nothing is drawn there, so it stays fully clear.
    expect(frame[0]).toBe(0)
    expect(frame.some(pixel => (pixel >>> 24) !== 0)).toBe(true)
  })
})

describe('parseColorRGB', () => {
  it.each([
    ['#0000f2', [0, 0, 242]],
    ['#8585ff', [133, 133, 255]],
    ['rgb(0, 0, 242)', [0, 0, 242]],
    ['color(srgb 0 0 0.949)', [0, 0, 242]]
  ])('reads %s', (value, expected) => {
    expect(parseColorRGB(value)).toEqual(expected)
  })

  it('never returns NaN for a form it cannot read', () => {
    expect(parseColorRGB('rebeccapurple')).toEqual([0, 0, 0])
  })
})
