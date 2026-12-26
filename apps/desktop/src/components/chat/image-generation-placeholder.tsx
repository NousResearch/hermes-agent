import { useStore } from '@nanostores/react'
import { type FC, useCallback, useEffect, useRef } from 'react'

import { useResizeObserver } from '@/hooks/use-resize-observer'
import { onThemeRepaint } from '@/hooks/use-theme-epoch'
import { createBudgetedLoop } from '@/lib/budgeted-loop'
import { $reducedEffects } from '@/store/reduced-effects'

type Rgb = { r: number; g: number; b: number }

const RAMP = ' .,:;-=+*#%@'

const FALLBACKS = {
  card: { r: 255, g: 255, b: 255 },
  muted: { r: 240, g: 240, b: 239 },
  foreground: { r: 36, g: 36, b: 36 },
  primary: { r: 207, g: 128, b: 109 },
  ring: { r: 185, g: 121, b: 105 }
} satisfies Record<string, Rgb>

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

const smoothstep = (edge0: number, edge1: number, value: number) => {
  const t = clamp((value - edge0) / (edge1 - edge0), 0, 1)

  return t * t * (3 - 2 * t)
}

const parseColor = (value: string, fallback: Rgb): Rgb => {
  const v = value.trim()

  const hex = v.match(/^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i)

  if (hex) {
    return { r: Number.parseInt(hex[1], 16), g: Number.parseInt(hex[2], 16), b: Number.parseInt(hex[3], 16) }
  }

  const rgb = v.match(/rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i)

  if (rgb) {
    return { r: Number(rgb[1]), g: Number(rgb[2]), b: Number(rgb[3]) }
  }

  // Chromium serialises `color-mix(in srgb, …)` as `color(srgb r g b / a)` with 0–1 floats.
  const srgb = v.match(/color\(\s*srgb\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)/i)

  return srgb
    ? {
        r: Math.round(Number(srgb[1]) * 255),
        g: Math.round(Number(srgb[2]) * 255),
        b: Math.round(Number(srgb[3]) * 255)
      }
    : fallback
}

const mix = (a: Rgb, b: Rgb, amount: number): Rgb => ({
  r: Math.round(a.r + (b.r - a.r) * amount),
  g: Math.round(a.g + (b.g - a.g) * amount),
  b: Math.round(a.b + (b.b - a.b) * amount)
})

const rgba = ({ r, g, b }: Rgb, alpha: number) => `rgba(${r}, ${g}, ${b}, ${alpha})`

const hash2 = (x: number, y: number) => {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453

  return n - Math.floor(n)
}

const noise2 = (x: number, y: number) => {
  const xi = Math.floor(x)
  const yi = Math.floor(y)
  const xf = x - xi
  const yf = y - yi
  const u = xf * xf * (3 - 2 * xf)
  const v = yf * yf * (3 - 2 * yf)
  const a = hash2(xi, yi)
  const b = hash2(xi + 1, yi)
  const c = hash2(xi, yi + 1)
  const d = hash2(xi + 1, yi + 1)

  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}

const fbm = (x: number, y: number) => {
  let value = 0
  let amplitude = 0.5
  let frequency = 1

  for (let i = 0; i < 4; i += 1) {
    value += amplitude * noise2(x * frequency, y * frequency)
    frequency *= 2.04
    amplitude *= 0.52
  }

  return value
}

type Theme = Record<keyof typeof FALLBACKS, Rgb>

const TOKENS = Object.keys(FALLBACKS) as (keyof typeof FALLBACKS)[]

// `--dt-*` resolve through `var()` chains into `color-mix()`, which
// getPropertyValue hands back verbatim — unreadable. Bouncing each token through
// a probe's `color` lets the browser compute it to a concrete color we can
// parse, so the canvas tracks the live theme instead of a hardcoded fallback.
const readTheme = (probe: HTMLElement): Theme =>
  Object.fromEntries(
    TOKENS.map(key => {
      probe.style.color = `var(--dt-${key})`

      return [key, parseColor(getComputedStyle(probe).color, FALLBACKS[key])]
    })
  ) as Theme

const fitCanvas = (canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D) => {
  const rect = canvas.getBoundingClientRect()
  const dpr = Math.min(window.devicePixelRatio || 1, 2)
  const width = Math.max(1, rect.width)
  const height = Math.max(1, rect.height)

  canvas.width = Math.round(width * dpr)
  canvas.height = Math.round(height * dpr)
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

  return { width, height }
}

const drawAsciiDiffusion = (
  ctx: CanvasRenderingContext2D,
  theme: Theme,
  width: number,
  height: number,
  time: number
) => {
  const bg = ctx.createLinearGradient(0, 0, width, height)
  bg.addColorStop(0, rgba(mix(theme.card, theme.primary, 0.08), 1))
  bg.addColorStop(0.54, rgba(mix(theme.card, theme.muted, 0.68), 1))
  bg.addColorStop(1, rgba(mix(theme.muted, theme.ring, 0.12), 1))
  ctx.fillStyle = bg
  ctx.fillRect(0, 0, width, height)

  const cycle = (time * 0.028) % 1

  const denoise = cycle < 0.82 ? smoothstep(0.02, 0.82, cycle) : 1 - smoothstep(0.82, 1, cycle)

  const fontSize = clamp(width / 58, 8, 13)
  const cellWidth = fontSize * 0.78
  const cellHeight = fontSize * 1.28
  const cols = Math.ceil(width / cellWidth)
  const rows = Math.ceil(height / cellHeight)
  // Normalise both axes by the shorter side so the radial bloom stays a circle
  // (not a squished ellipse) when the frame isn't landscape.
  const short = Math.min(width, height)
  const centerX = 0.53 + Math.sin(time * 0.055) * 0.02
  const centerY = 0.5 + Math.cos(time * 0.048) * 0.02
  const timestep = Math.floor(time * 1.15)
  const timestepBlend = smoothstep(0, 1, time * 1.15 - timestep)

  ctx.font = `${fontSize}px "SF Mono", "Cascadia Code", Menlo, Consolas, monospace`
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  for (let row = -1; row <= rows + 1; row += 1) {
    for (let col = -1; col <= cols + 1; col += 1) {
      const x = col * cellWidth + cellWidth * 0.5
      const y = row * cellHeight + cellHeight * 0.5
      const sx = (x - centerX * width) / short
      const sy = (y - centerY * height) / short
      const dx = sx * 1.2
      const dy = sy * 0.95
      const radius = Math.hypot(dx, dy)
      const angle = Math.atan2(dy, dx)

      const bloom =
        Math.exp(-(radius * radius) / 0.075) * 0.72 +
        Math.exp(-((radius - (0.28 + Math.sin(angle * 5 + time * 0.16) * 0.035)) ** 2) / 0.0028) * 0.8

      const contour =
        Math.exp(-((Math.sin(angle * 3 + radius * 17 - time * 0.17) * 0.5 + 0.5 - radius) ** 2) / 0.016) * 0.38

      const stem = Math.exp(-((sx + 0.05) ** 2 / 0.004 + (sy - 0.25) ** 2 / 0.08)) * 0.46

      const latent = clamp(bloom + contour + stem, 0, 1)
      const staticA = hash2(col + timestep * 19, row - timestep * 11)

      const staticB = hash2(col + (timestep + 1) * 19, row - (timestep + 1) * 11)

      const staticNoise = staticA + (staticB - staticA) * timestepBlend
      const livingNoise = fbm(col * 0.12 + time * 0.024, row * 0.12 - time * 0.018)
      const denoiseWave = Math.exp(-((radius - denoise * 0.62) ** 2) / 0.006)

      const signal = clamp(
        staticNoise * (1 - denoise) +
          latent * denoise +
          (livingNoise - 0.45) * (0.45 - denoise * 0.26) +
          denoiseWave * 0.3,
        0,
        1
      )

      const dropoutA = hash2(col - timestep * 7, row + timestep * 13)

      const dropoutB = hash2(col - (timestep + 1) * 7, row + (timestep + 1) * 13)

      const dropout = dropoutA + (dropoutB - dropoutA) * timestepBlend

      if (dropout > 0.35 + signal * 0.68) {
        continue
      }

      const glyph = RAMP[clamp(Math.floor(signal * (RAMP.length - 1)), 0, RAMP.length - 1)]

      if (glyph === ' ') {
        continue
      }

      const jitter = (1 - denoise) * 1.35 + (1 - latent) * 0.45
      const jx = (noise2(col * 0.31, row * 0.31 + time * 0.09) - 0.5) * jitter
      const jy = (noise2(col * 0.27 - time * 0.085, row * 0.27) - 0.5) * jitter
      const tintAmount = clamp(latent * 0.7 + denoiseWave * 0.4, 0, 1)
      const warm = mix(theme.primary, theme.ring, hash2(col, row))
      const tint = mix(theme.foreground, warm, tintAmount)
      const alpha = clamp(0.12 + signal * 0.68 + denoiseWave * 0.16, 0, 0.86)

      if (signal > 0.58 && denoise > 0.34) {
        ctx.fillStyle = rgba(theme.ring, alpha * 0.2)
        ctx.fillText(glyph, x + jx + 0.75, y + jy - 0.45)
        ctx.fillStyle = rgba(theme.primary, alpha * 0.18)
        ctx.fillText(glyph, x + jx - 0.75, y + jy + 0.45)
      }

      ctx.fillStyle = rgba(tint, alpha)
      ctx.fillText(glyph, x + jx, y + jy)
    }
  }

  const veil = ctx.createRadialGradient(
    width * centerX,
    height * centerY,
    0,
    width * centerX,
    height * centerY,
    Math.min(width, height) * (0.35 + denoise * 0.3)
  )

  veil.addColorStop(0, rgba(theme.card, 0.08 + denoise * 0.12))
  veil.addColorStop(0.52, rgba(theme.card, 0.05))
  veil.addColorStop(1, rgba(theme.card, 0))
  ctx.fillStyle = veil
  ctx.fillRect(0, 0, width, height)
}

// Cap concurrent animated instances — each rAF loop redraws the full canvas
// every frame, so N instances multiply the CPU/GPU cost linearly (#79077).
// Beyond the cap the canvas still mounts (so layout/layout is unchanged) but
// the animation loop is skipped, giving a zero-cost static placeholder.
const MAX_ANIMATED_INSTANCES = 2
let activeAnimatedCount = 0

/** Quiet time after the last size change before a placeholder is refitted. */
const REFIT_SETTLE_MS = 100

export const DiffusionCanvas: FC = () => {
  const reducedEffects = useStore($reducedEffects)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const sizeRef = useRef({ width: 0, height: 0 })
  const themeRef = useRef<Theme>(FALLBACKS)
  // Time of the frame on screen; stays 0 for a still placeholder.
  const timeRef = useRef(0)

  const repaint = useCallback(() => {
    const ctx = canvasRef.current?.getContext('2d')
    const { width, height } = sizeRef.current

    if (ctx) {
      drawAsciiDiffusion(ctx, themeRef.current, width, height, timeRef.current)
    }
  }, [])

  // Sizing a canvas erases it, and a still placeholder (or a paused one) has no
  // next frame to repaint it: it stayed an empty box of reserved height. So an
  // unchanged size (the observer's first delivery) is left alone, and a real
  // one is refitted and repainted once it settles; CSS stretches the drawn
  // frame meanwhile, so a pane drag does not redraw every placeholder per step.
  const refitTimerRef = useRef(0)

  const fitToContainer = useCallback(() => {
    window.clearTimeout(refitTimerRef.current)
    const rect = canvasRef.current?.getBoundingClientRect()

    if (!rect || (Math.max(1, rect.width) === sizeRef.current.width && Math.max(1, rect.height) === sizeRef.current.height)) {
      return
    }

    refitTimerRef.current = window.setTimeout(() => {
      const canvas = canvasRef.current
      const ctx = canvas?.getContext('2d')

      if (canvas && ctx) {
        sizeRef.current = fitCanvas(canvas, ctx)
        repaint()
      }
    }, REFIT_SETTLE_MS)
  }, [repaint])

  useEffect(() => () => window.clearTimeout(refitTimerRef.current), [])

  useResizeObserver(fitToContainer, canvasRef)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const probe = document.createElement('span')
    probe.style.cssText = 'position:absolute;width:0;height:0;visibility:hidden;pointer-events:none'
    document.documentElement.appendChild(probe)

    const sync = () => {
      themeRef.current = readTheme(probe)
    }

    sync()

    // Re-resolve when the theme repaints (`applyTheme` toggles `.dark` and
    // rewrites inline custom props on the root) instead of per animation frame.
    // It also fires when a skin's layout variables move (a rail drag), so only
    // a palette that really changed repaints.
    const unsubscribe = onThemeRepaint(() => {
      const previous = JSON.stringify(themeRef.current)
      sync()

      if (JSON.stringify(themeRef.current) !== previous) {
        repaint()
      }
    })

    return () => {
      unsubscribe()
      probe.remove()
    }
  }, [repaint])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')

    if (!canvas || !ctx) {
      return
    }

    sizeRef.current = fitCanvas(canvas, ctx)
    repaint()

    // Over the concurrent cap — keep that one static frame, skip the loop so
    // extra instances are zero-cost (#79077). Each animated instance redraws
    // its full canvas per frame, so N instances multiply cost linearly.
    if (reducedEffects || activeAnimatedCount >= MAX_ANIMATED_INSTANCES) {
      return
    }

    activeAnimatedCount++

    // 15fps is visually equivalent for this placeholder shimmer and does 4x
    // fewer full-canvas redraws than display cadence (#79077). The loop also
    // pauses while the window is hidden/minimized/unfocused (#88396).
    const loop = createBudgetedLoop(
      now => {
        const { width, height } = sizeRef.current
        timeRef.current = now / 1000
        ctx.clearRect(0, 0, width, height)
        drawAsciiDiffusion(ctx, themeRef.current, width, height, timeRef.current)
      },
      { fps: 15 }
    )

    return () => {
      loop.dispose()
      activeAnimatedCount--
    }
  }, [repaint, reducedEffects])

  return <canvas className="absolute inset-0 h-full w-full" ref={canvasRef} />
}
