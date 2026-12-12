/**
 * dom.ts — browser glue for the wing-breeze engine (framework-free).
 *
 *   const wb = await mountWingBreeze(canvas, { src: '/assets/wing-engraved.png', settings })
 *   wb.update({ dissolve: { strengthPct: 60 } })   // live changes
 *   wb.destroy()
 *
 * - Sizes the canvas to its CSS box × devicePixelRatio and keeps it in sync (ResizeObserver).
 * - `settings.wing.dotSize` is treated as CSS pixels here (multiplied by devicePixelRatio, rounded).
 * - Honours reduced motion — the OS preference and the renderer's own pause switch
 *   (`[data-renderer-animations-paused]`) — by drawing a single still frame, and stops the rAF loop
 *   while the window is hidden, resuming it when the window comes back if it was still playing.
 * - With no 2D context (jsdom in tests, a blocked canvas) or a picture that never decodes, it hands
 *   back an inert handle instead of throwing, so a caller may mount unconditionally.
 */
import { prefersReducedMotion } from '@/hooks/use-media-query'

import {
  createWingBreeze,
  type DeepPartial,
  type RGBAImage,
  type WingBreeze,
  type WingBreezeSettings,
  withDefaults
} from './engine'

export interface MountOptions {
  /** URL of the wing picture (PNG with alpha), or an already-decoded image. */
  src: string | RGBAImage
  settings?: DeepPartial<WingBreezeSettings>
  /** Start playing immediately (default true). */
  autoplay?: boolean
  /** Ignore the CSS box and render at exactly settings.width × settings.height device px. */
  fixedSize?: boolean
  /** Time scale (1 = real time). */
  speed?: number
}

export interface MountedWingBreeze {
  readonly engine: WingBreeze
  update(partial: DeepPartial<WingBreezeSettings>): void
  play(): void
  pause(): void
  /** Jump to a time in seconds (also draws it). */
  seek(t: number): void
  destroy(): void
}

export async function loadRGBA(url: string): Promise<RGBAImage> {
  const img = new Image()
  img.decoding = 'async'
  img.src = url
  await img.decode()
  const c = document.createElement('canvas')
  c.width = img.naturalWidth
  c.height = img.naturalHeight
  const x = c.getContext('2d', { willReadFrequently: true })
  if (!x) {
    throw new Error('wing-breeze: no 2D context to read the picture with')
  }
  x.drawImage(img, 0, 0)
  const d = x.getImageData(0, 0, c.width, c.height)
  return { width: d.width, height: d.height, data: d.data }
}

/** A handle that owns a canvas-less engine: every call is a no-op, so nothing needs a DOM. */
function inertMount(): MountedWingBreeze {
  const engine = createWingBreeze(
    { width: 1, height: 1, data: new Uint8ClampedArray(4) },
    { width: 16, height: 16, flap: { enabled: false } }
  )
  return { engine, update() {}, play() {}, pause() {}, seek() {}, destroy() {} }
}

export async function mountWingBreeze(canvas: HTMLCanvasElement, opts: MountOptions): Promise<MountedWingBreeze> {
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    return inertMount()
  }
  let source: RGBAImage
  try {
    source = typeof opts.src === 'string' ? await loadRGBA(opts.src) : opts.src
  } catch {
    return inertMount()
  }

  let user = withDefaults(opts.settings)
  const speed = opts.speed ?? 1
  // Reduced motion is read at mount: the OS setting or the renderer's pause switch draws one frame.
  const frozen = prefersReducedMotion() || document.documentElement.hasAttribute('data-renderer-animations-paused')

  const sized = (): DeepPartial<WingBreezeSettings> => {
    if (opts.fixedSize) {
      return user
    }
    const dpr = window.devicePixelRatio || 1
    const r = canvas.getBoundingClientRect()
    const w = Math.max(16, Math.round(r.width * dpr)),
      h = Math.max(16, Math.round(r.height * dpr))
    return {
      ...user,
      width: w,
      height: h,
      wing: { ...user.wing, dotSize: Math.max(1, Math.round(user.wing.dotSize * dpr)) }
    }
  }
  const engine = createWingBreeze(source, sized())
  let image: ImageData | null = null
  let buf: Uint32Array | null = null
  const draw = (t: number) => {
    const { width: w, height: h } = engine.settings
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
    }
    if (!buf || !image || image.width !== w || image.height !== h) {
      image = ctx.createImageData(w, h)
      buf = new Uint32Array(image.data.buffer)
    }
    engine.render(t, buf)
    ctx.putImageData(image, 0, 0)
  }

  let playing = (opts.autoplay ?? true) && !frozen
  let raf = 0,
    t0 = performance.now(),
    tNow = 0
  const tick = (now: number) => {
    tNow = ((now - t0) / 1000) * speed
    draw(tNow)
    raf = requestAnimationFrame(tick)
  }
  const start = () => {
    if (!playing || raf) {
      return
    }
    t0 = performance.now() - (tNow / speed) * 1000
    raf = requestAnimationFrame(tick)
  }
  const stop = () => {
    if (raf) {
      cancelAnimationFrame(raf)
    }
    raf = 0
  }
  const onVisibility = () => {
    if (document.hidden) {
      stop()
    } else {
      start()
    }
  }

  const ro =
    opts.fixedSize || typeof ResizeObserver === 'undefined'
      ? null
      : new ResizeObserver(() => {
          engine.update(sized())
          if (!playing) {
            draw(tNow)
          }
        })
  ro?.observe(canvas)
  document.addEventListener('visibilitychange', onVisibility)
  if (playing) {
    start()
  } else {
    draw(0)
  }

  return {
    engine,
    update(partial) {
      user = withDefaults(partial, user)
      engine.update(sized())
      if (!playing) {
        draw(tNow)
      }
    },
    // Motion is off for this window (the OS preference or the renderer's pause switch): the still
    // frame stays still even if a caller asks for playback.
    play() {
      if (frozen) {
        return
      }
      playing = true
      if (!document.hidden) {
        start()
      }
    },
    pause() {
      playing = false
      stop()
    },
    seek(t) {
      tNow = t
      t0 = performance.now() - (t / speed) * 1000
      draw(t)
    },
    destroy() {
      stop()
      ro?.disconnect()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }
}
